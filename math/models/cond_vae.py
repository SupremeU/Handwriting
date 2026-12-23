import sys
from tqdm import tqdm

import torch
import torch.nn as nn
import numpy as np
import torch.distributed as dist
from .gcn import GraphTripleConvNet, _init_weights, build_mlp, GraphTripleConv
class AttentionModule2(torch.nn.Module):

    def __init__(self, dim):
        super(AttentionModule2, self).__init__()
        self.dim = dim
        self.setup_weights()
        self.init_parameters()

    def setup_weights(self):
        self.weight_matrix = torch.nn.Parameter(torch.Tensor(self.dim, self.dim))

    def init_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight_matrix)

    def forward(self, embedding, obj_to_img):
        representations = []
        N = obj_to_img.data.max().item() + 1
        for i in range(N):
            emb = embedding[obj_to_img == i]
            O, D = emb.shape
            global_context = torch.mean(torch.matmul(emb, self.weight_matrix), dim=0)
            transformed_global = torch.tanh(global_context)
            sigmoid_scores = torch.sigmoid(torch.mm(emb, transformed_global.view(-1, 1)))
            representation = torch.mm(torch.t(emb), sigmoid_scores).reshape(1, -1)
            representations.append(representation)
        return torch.cat(representations, dim=0)


class LayoutDiscriminator(nn.Module):
    def __init__(self, vocab):
        super(LayoutDiscriminator, self).__init__()
        self.vocab = vocab
        num_objs = len(vocab['object_idx_to_name'])
        num_preds = len(vocab['pred_idx_to_name'])
        self.obj_embeddings = nn.Embedding(num_objs + 1, 64)
        self.pred_embeddings = nn.Embedding(num_preds, 64)
        self.model = nn.Sequential(
            nn.Linear(64, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        self.linear = nn.Sequential(
            nn.Linear(64 + 4, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
        )
        gconv_kwargs = {
            'input_dim_obj': 64,
            'input_dim_pred': 64,
            'hidden_dim': 64,
            'pooling': 'avg'
        }
        self.gconv = GraphTripleConv(**gconv_kwargs)
        self.gconv_net = GraphTripleConvNet(**gconv_kwargs)
        self.encoder = AttentionModule2(dim=64)
        self.fuse_linear = nn.Linear(128, 64)
        self.apply(weight_init)

    def forward(self, objs, boxes, triples, obj_to_img):
        boxes = self._normalize(boxes)
        objs_vecs = self.obj_embeddings(objs)
        objs_vecs = torch.cat([objs_vecs, boxes], dim=1)
        objs_vecs = self.linear(objs_vecs)
        s, p, o = triples.chunk(3, dim=1)
        s, p, o = [x.squeeze(1) for x in [s, p, o]]
        edges = torch.stack([s, o], dim=1)
        pred_vecs = self.pred_embeddings(p)
        objs_vecs, pred_vecs = self.gconv(objs_vecs, pred_vecs, edges)
        objs_vecs, pred_vecs = self.gconv_net(objs_vecs, pred_vecs, edges)
        graph_embeddings = self.encoder(objs_vecs, obj_to_img)

        validity = self.model(graph_embeddings)
        return validity

    def _normalize(self, boxes):
        with torch.no_grad():
            m = boxes.mean(dim=0)
            s = boxes.std(dim=0)
        return (boxes - m) / (s + 1e-7)

def weight_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv2d') != -1:
         torch.nn.init.xavier_normal_(m.weight.data)
         torch.nn.init.constant_(m.bias.data, 0.0)
    elif classname.find('Linear') != -1:
         torch.nn.init.xavier_normal_(m.weight)
         torch.nn.init.constant_(m.bias, 0.0)


class SceneVAEModel(nn.Module):
    """
    VAE-based network for scene generation and manipulation from a scene graph.
    It has a separate embedding of shape and bounding box latents.
    """
    def __init__(self, args, num_objs, num_rels):
        super(SceneVAEModel, self).__init__()

        gconv_dim = args.model.embedding_dim          # 64
        gconv_hidden_dim = gconv_dim * 4        # 64 * 4
        box_embedding_dim = args.model.embedding_dim  # 64
        obj_embedding_dim = args.model.embedding_dim  # 64


        self.obj_embeddings_encoder = nn.Embedding(num_objs + 1, obj_embedding_dim)
        self.obj_embeddings_decoder = nn.Embedding(num_objs + 1, obj_embedding_dim)
        self.rel_embeddings_encoder = nn.Embedding(num_rels, args.model.embedding_dim * 2)
        self.rel_embeddings_decoder = nn.Embedding(num_rels, args.model.embedding_dim * 2)
        self.box_embeddings = nn.Linear(4, box_embedding_dim)

        self.mlp_mean_var = build_mlp(
            [args.model.embedding_dim * 2, gconv_hidden_dim, args.model.embedding_dim * 2], 
            batch_norm="batch",
            final_nonlinearity=True
        )
        self.mlp_mean = build_mlp(
            [args.model.embedding_dim * 2, box_embedding_dim], 
            batch_norm="batch", 
            final_nonlinearity=False
        )
        self.mlp_var = build_mlp(
            [args.model.embedding_dim * 2, box_embedding_dim], 
            batch_norm="batch",  
            final_nonlinearity=False
        )
        self.mlp_box = build_mlp(
            [args.model.embedding_dim * 2, gconv_hidden_dim, 4], 
            batch_norm="batch", 
            final_nonlinearity=False
        )
        # self.mlp_box = build_mlp(
        #     [args.embedding_dim * 2 + 512, gconv_hidden_dim, 4], 
        #     batch_norm="batch", 
        #     final_nonlinearity=True
        # )

        self.cond_mlp = build_mlp(
            [gconv_dim * 2, 960, 512], 
            batch_norm="batch", 
            final_nonlinearity=False
        )

        gconv_encoder_kwargs = {
            'input_dim_obj':        gconv_dim * 2,
            'input_dim_pred':       gconv_dim * 2,
            'hidden_dim':           gconv_hidden_dim,
            'num_layers':           5,
            'pooling':              'avg',
            'mlp_normalization':    'batch',
            'residual':             True
        }

        gconv_decoder_kwargs = {
            'input_dim_obj':        gconv_dim * 2,
            'input_dim_pred':       gconv_dim * 2,
            'hidden_dim':           gconv_hidden_dim,
            'num_layers':           5,
            'pooling':              'avg',
            'mlp_normalization':    'batch',
            'residual':             True
        }

        gconv_conditioner_kwargs = {
            'input_dim_obj':        gconv_dim * 2,
            'input_dim_pred':       gconv_dim * 2,
            'hidden_dim':           gconv_hidden_dim,
            'num_layers':           5,
            'pooling':              'avg',
            'mlp_normalization':    'batch',
            'residual':             True
        }

        self.gconv_encoder = GraphTripleConvNet(**gconv_encoder_kwargs)
        self.gconv_decoder = GraphTripleConvNet(**gconv_decoder_kwargs)
        self.gconv_conditioner = GraphTripleConvNet(**gconv_conditioner_kwargs)

        # initialization
        self.box_embeddings.apply(_init_weights)
        self.mlp_mean_var.apply(_init_weights)
        self.mlp_mean.apply(_init_weights)
        self.mlp_var.apply(_init_weights)
        self.mlp_box.apply(_init_weights)


    def encoder(self, objs, boxes, triples, obj_to_img=None):
        O, T = objs.size(0), triples.size(0)
        s, p, o = triples.chunk(3, dim=1)               # Shape: (T, 1), s-subject, p-predicate (relation), o-object
        s, p, o = [x.squeeze(1) for x in [s, p, o]]     # Shape: (T,)
        edges = torch.stack([s, o], dim=1)              # Shape: (T, 2)

        #Relation Embeding
        rel_embs = self.rel_embeddings_encoder(p)                 # Shape: (T, embedding_dim * 2) = (T, 64 * 2)

        # Node Embeding
        obj_embs = self.obj_embeddings_encoder(objs)                # Shape: (O, embedding_dim) = (O, 64)
        box_embs = self.box_embeddings(boxes)                       # Shape: (O, embedding_dim) = (O, 64)
        obj_embs = torch.cat([obj_embs, box_embs], dim=1)           # Shape: (O, clip_dim + embedding_dim * 2) = (O, 512 + 64 * 2)
        
        # Encoding
        all_embs, _ = self.gconv_encoder(obj_embs, rel_embs, edges)     # Shape: (O, clip_dim + embedding_dim * 2) = (O, 512 + 64 * 2)
        all_embs = self.mlp_mean_var(all_embs)                          # Shape: (O, embedding_dim * 2) = (O, 64 * 2)

        mu = self.mlp_mean(all_embs)                                    # Shape: (O, embedding_dim) = (O, 64)
        logvar = self.mlp_var(all_embs)                                 # Shape: (O, embedding_dim) = (O, 64)

        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decoder(self, objs, z, triples, obj_to_img=None):
        s, p, o = triples.chunk(3, dim=1)               # (T, 1) each
        s, p, o = [x.squeeze(1) for x in [s, p, o]]     # (T,) each
        edges = torch.stack([s, o], dim=1)              # (T, 2)

        rel_embs = self.rel_embeddings_decoder(p)       # (T, embedding_dim)
        obj_embs = self.obj_embeddings_decoder(objs)    # (O, embedding_dim)
        obj_embs = torch.cat([obj_embs, z], dim=1)      # (O, embedding_dim * 2)

        all_embs, _ = self.gconv_decoder(obj_embs, rel_embs, edges)  # (O, embedding_dim * 2)
        
        box_pred = self.mlp_box(all_embs)                              # (O, 4)

        return torch.sigmoid(box_pred)
    
    def conditioner(self, objs, z, triples, obj_to_img=None):
        s, p, o = triples.chunk(3, dim=1)
        s, p, o = [x.squeeze(1) for x in [s, p, o]]
        edges = torch.stack([s, o], dim=1)

        rel_embs = self.rel_embeddings_decoder(p)
        obj_embs = self.obj_embeddings_decoder(objs)
        obj_embs = torch.cat([obj_embs, z], dim=1)                     

        graph_embs, _ = self.gconv_conditioner(obj_embs, rel_embs, edges)  
              
        cond_embs = self.cond_mlp(graph_embs)                      
        cond_embs = torch.unsqueeze(cond_embs, dim=0)                   

        uncond_embs = self.cond_mlp(obj_embs)                        
        uncond_embs = torch.unsqueeze(uncond_embs, dim=0)             

        return uncond_embs, cond_embs
    def forward(self, objs, boxes, triples, obj_to_img=None):
        mu, logvar = self.encoder(objs, boxes, triples, obj_to_img)
  
        z = self.reparameterize(mu, logvar)

        box_pred = self.decoder(objs, z, triples, obj_to_img)
        uncond_embs, cond_embs = self.conditioner(objs, z, triples, obj_to_img)
        
        return mu, logvar, box_pred, cond_embs

    def sample(self, mean_est, cov_est, objs, triples, obj_to_img, device='cuda'):
        with torch.no_grad():
            z = torch.from_numpy(np.random.multivariate_normal(mean_est, cov_est, objs.size(0))).float().to(device)
            box_pred = self.decoder(objs, z, triples, obj_to_img)
            uncond_embs, cond_embs = self.conditioner(objs, z, triples, obj_to_img)
            return box_pred, cond_embs
    
    def collect_data_statistics(self, train_loader, logger=None, device='cuda'):
        if logger is not None:
            logger.info('Collecting data statistics...')
        pbar = tqdm(train_loader, file=sys.stdout, dynamic_ncols=True)
        mean_cat = []
        for idx, batch in enumerate(pbar):
            imgs, objs, layout, triples, obj_to_img, triple_to_img, name, meta_data = batch
            objs, triples, layout, obj_to_img = objs.to(device), triples.to(device), layout.to(device), obj_to_img.to(device)
            
            mean, logvar = self.encoder(objs, layout, triples, obj_to_img)
            mean, logvar = mean.cpu().clone(), logvar.cpu().clone()

            mean = mean.data.cpu().clone()
            mean_cat.append(mean)

        mean_cat = torch.cat(mean_cat, dim=0)
        mean_est = torch.mean(mean_cat, dim=0, keepdim=True)   # Shape: (1, embedding_dim) = (1, 64)
        cov_est = np.cov((mean_cat - mean_est).numpy().T)
        mean_est = mean_est[0]

        return mean_est, cov_est
