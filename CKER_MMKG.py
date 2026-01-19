
import os
import numpy as np
from sentence_transformers import SentenceTransformer, util
import torch
from tqdm import tqdm
import torch
import torch.nn as nn
import json
from collections import Counter
from openai import OpenAI
import re
import time
import pickle

class MMKG_info_loader:
    def __init__(self, dataset, ratio):
        self.dataset = dataset
        self.ratio = ratio
        self.aligned_pair_list = None
        self.unaligned_kg1_ent = None
        self.unaligned_kg2_ent = None
        self.id_name = self.name_load()
        self.name_id = self.name_id_load()
        self.id_rel = self.rel_load()
        self.id_attr = self.attr_load()
        self.id_neighbor = self.neighbor_load()
        self.kg1_ent = self.ent_load('ent_ids_2')
        self.kg2_ent = self.ent_load('ent_ids_1')

    def ent_load(self,kg_side='ent_ids_1'):
        path = f"../data/MMKG/seed0.2/{self.dataset.replace('_','-')}/{kg_side}"
        ent_dict = {}
        count = 0
        with open(path, 'r') as f:
            for line in f:
                line = line.strip()
                _, ent_name = line.split('\t')
                ent_dict[count] = ent_name
                count += 1
        return ent_dict
             

    def name_load(self):
        path = '../data/MMKG/MMEA_name'
        if 'DB' in self.dataset:
            f1_name = 'DB_name.txt'
            f2_name = 'FB_DB_name.txt'
        else:
            f1_name = 'YAGO_name.txt'
            f2_name = 'FB_YAGO_name.txt'
        id_name = {}
        with open(os.path.join(path, f1_name), 'r') as f:
            for line in f:
                id_, name = line.strip().split(' ')
                name = name.replace('_', ' ')
                if name != 'Null':
                    id_name[int(id_)] = name[1:-1]

        with open(os.path.join(path, f2_name), 'r') as f:
            for line in f:
                id_, name = line.strip().split(' ')
                name = name.replace('_', ' ')
                if name != 'Null':
                    id_name[int(id_)] = name[:-1]
        return id_name
    
    def name_id_load(self):
        Name_id = {}
        path = '../data/MMKG/MMEA_name'
        if 'DB' in self.dataset:
            f1_name = 'DB_name.txt'
            f2_name = 'FB_DB_name.txt'
        else:
            f1_name = 'YAGO_name.txt'
            f2_name = 'FB_YAGO_name.txt'
        with open(os.path.join(path, f1_name), 'r') as f:
            for line in f:
                id_, name = line.strip().split(' ')
                if name != 'Null':
                    name_ = name[1:-1]
                    if name_ in Name_id.keys():
                        Name_id[name_].append(int(id_))
                    else:
                        Name_id[name_] = [int(id_)]
        with open(os.path.join(path, f2_name), 'r') as f:
            for line in f:
                id_, name = line.strip().split(' ')
                name = name.replace('_', ' ')
                if name != 'Null':
                    name_ = name[:-1]
                    if name_ in Name_id.keys():
                        Name_id[name_].append(int(id_))
                    else:
                        Name_id[name_] = [int(id_)]
        return Name_id
    
    def rel_load(self):
        if 'DB' in self.dataset:
            filename = 'DB_FB_Rel_Rel_v2.txt'
        else:
            filename = 'YG_FB_Rel_Rel_v2.txt'
        path = '../data/MMKG/Rel-text/'
        id_rel = {}
        count = 0
        with open(os.path.join(path, filename), 'r') as f:
            for i, line in enumerate(f):
                line_ = line.strip()
                try:
                    id_rel[i] = self.rel_filter(line_)
                except:
                    id_rel[i] = []
                    count += 1
        return id_rel
    
    def rel_filter(self, text):
        result = []
        relation_part = text.split("Relation: ")[-1]
        relations = [r.strip() for r in relation_part.split(",") if r.strip()]
        for relation in relations:
            parts = relation.split("--")
            if len(parts) == 2:
                predicate = parts[0].split("/")[-1].replace(">", "").replace("_", ":")
                if "#" in predicate:
                    predicate = predicate.split("#")[-1]
                obj = parts[1].split("/")[-1].replace("<", "").replace(">", "").strip()
                obj = obj.replace('_', ' ')
                result.append(f"{predicate}--{obj}")
        return result
    
    def attr_load(self):
        if 'DB' in self.dataset:
            filename = 'DB_FB_Attr_short_dsv3_v2.txt'
        else:
            filename = 'YG_FB_Attr_short_dsv3_v2.txt'
        path = '../data/MMKG/Attr_text/'
        id_attr = {}
        with open(os.path.join(path, filename), 'r') as f:
            for i, line in enumerate(f):
                line_ = line.strip()
                # id_attr[i] = line_
                attr_item_list = line_.split('^^^')
                new_attr = []
                for it in attr_item_list:
                    if '|||' in it:
                        new_attr.append(it)
                id_attr[i] = new_attr
        return id_attr

    def neighbor_load(self):
        triple1_path = f"../data/MMKG/seed{self.ratio}/{self.dataset.replace('_','-')}/triples_1_"
        triple2_path = f"../data/MMKG/seed{self.ratio}/{self.dataset.replace('_','-')}/triples_2_"

        def trip_load(path):
            trip_dic = {}
            with open(path,'r') as f:
                for line in f:
                    ent1, _, ent2 = line.strip().split('\t')
                    if ent1 not in trip_dic.keys():
                        trip_dic[int(ent1)] = [int(ent2)]
                    else:
                        trip_dic[int(ent1)].append(int(ent2))

                    if ent2 not in trip_dic.keys():
                        trip_dic[int(ent2)] = [int(ent1)]
                    else:
                        trip_dic[int(ent2)].append(int(ent1))
            return trip_dic
        
        trip_1_dic = trip_load(triple1_path)
        trip_2_dic = trip_load(triple2_path)

        trip_dic = trip_1_dic | trip_2_dic

        return trip_dic

def precompute_and_save_embeddings(dataset_name='FB15K_DB15K'):
    dataset = MMKG_info_loader(dataset=dataset_name)
    print(f"Loaded {len(dataset.id_name)} entities")
    all_ids = sorted(set(dataset.id_name.keys()) | set(dataset.id_rel.keys()) | set(dataset.id_attr.keys()))
    print(f"Total unique entities: {len(all_ids)}")
    name_texts = []
    rel_texts = []
    attr_texts = []

    for eid in all_ids:
        name = dataset.id_name.get(eid, '')
        name_texts.append(name)
        rel_list = dataset.id_rel.get(eid, [])
        rel_text = ', '.join(rel_list) if rel_list else ''
        rel_texts.append(rel_text)
        attr_list = dataset.id_attr.get(eid, [])
        attr_texts.append(', '.join(attr_list))  
    print("Loading BGE model...")
    model = SentenceTransformer('/data/LLMs/BAAI/bge-base-en-v1.5')
    model = model.to('cuda')
    model.eval()
    def encode_texts(texts, desc):
        embeddings = []
        batch_size = 128
        for i in tqdm(range(0, len(texts), batch_size), desc=desc):
            batch = texts[i:i+batch_size]
            batch = [t if t.strip() else " " for t in batch]
            with torch.no_grad():
                emb = model.encode(batch, normalize_embeddings=True, batch_size=len(batch), show_progress_bar=False)
            embeddings.append(emb)
        return np.concatenate(embeddings)

    print("Encoding name...")
    name_embs = encode_texts(name_texts, "Encoding name")
    
    print("Encoding rel...")
    rel_embs = encode_texts(rel_texts, "Encoding rel")
    
    print("Encoding attr...")
    attr_embs = encode_texts(attr_texts, "Encoding attr")
    save_dir = f"MMKG_emb/{dataset_name}/"
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, "entity_ids.npy"), np.array(all_ids))
    np.save(os.path.join(save_dir, "name_embs.npy"), name_embs.astype(np.float16))   # 节省空间
    np.save(os.path.join(save_dir, "rel_embs.npy"), rel_embs.astype(np.float16))
    np.save(os.path.join(save_dir, "attr_embs.npy"), attr_embs.astype(np.float16))

    print(f"\nAll embeddings saved successfully!")
    print(f"Path: {save_dir}")
    print(f"Example: entity 0 name embedding shape: {name_embs[all_ids.index(0)].shape if 0 in all_ids else 'N/A'}")


def precompute_and_save_image_embedding(dataset_name='FB15K_DB15K'):
    dataset = MMKG_info_loader(dataset=dataset_name, ratio=0.2)

    if 'DB' in dataset_name:
        with open('image_embed_1/db15k.npy', 'rb') as f:
            kg1_image_emb = pickle.load(f)
        with open('image_embed_1/db15k', 'rb') as f:
            kg1_id2img = pickle.load(f)
    else:
        with open('image_embed_1/yago15k.npy', 'rb') as f:
            kg1_image_emb = pickle.load(f)
        with open('image_embed_1/yago15k', 'rb') as f:
            kg1_id2img = pickle.load(f)

    with open('image_embed_1/fb15k.npy', 'rb') as f:
        kg2_image_emb = pickle.load(f)
    with open('image_embed_1/fb15k', 'rb') as f:
        kg2_id2img = pickle.load(f)

    dim = kg1_image_emb.shape[1]
    def pool_features(id2img_map, raw_embs, entity_num, dim):
        pooled_embs = np.zeros((entity_num, dim))
        for i in tqdm(range(entity_num), desc="Pooling Image Features"):
            img_indices = id2img_map.get(i, [])
            if len(img_indices) > 0:
                vecs = raw_embs[img_indices]
                mean_vec = np.mean(vecs, axis=0)
                norm = np.linalg.norm(mean_vec)
                if norm > 1e-6:
                    mean_vec = mean_vec / norm
                pooled_embs[i] = mean_vec
            else:
                pass
        return pooled_embs
    print("Processing Source KG images...")
    source_pooled = pool_features(kg1_id2img, kg1_image_emb, len(dataset.kg1_ent), dim)
    
    print("Processing Target KG images...")
    target_pooled = pool_features(kg2_id2img, kg2_image_emb, len(dataset.kg2_ent), dim)
    final_image_embs = np.concatenate([source_pooled, target_pooled], axis=0)
    print(final_image_embs.shape)
    save_path = f"MMKG_emb/{dataset_name}"
    np.save(f"{save_path}/image_embs.npy", final_image_embs.astype(np.float32))
    print(f"Success! Saved image_embs.npy with shape {final_image_embs.shape}")


def load_precomputed_embeddings(dataset_name='FB15K_DB15K'):
    save_dir = f"MMKG_emb/{dataset_name}/"
    if not os.path.exists(os.path.join(save_dir, "entity_ids.npy")):
        raise FileNotFoundError(f"Precomputed embeddings not found! Please run precompute_and_save_embeddings('{dataset_name}') first.")
    
    entity_ids = np.load(os.path.join(save_dir, "entity_ids.npy"))
    name_embs = np.load(os.path.join(save_dir, "name_embs.npy"))
    rel_embs = np.load(os.path.join(save_dir, "rel_embs.npy"))
    attr_embs = np.load(os.path.join(save_dir, "attr_embs.npy"))
    name_dict = {eid: emb for eid, emb in zip(entity_ids, name_embs)}
    rel_dict  = {eid: emb for eid, emb in zip(entity_ids, rel_embs)}
    attr_dict = {eid: emb for eid, emb in zip(entity_ids, attr_embs)}

    print(f"Precomputed embeddings loaded! ({len(entity_ids)} entities)")
    return name_dict, rel_dict, attr_dict

def load_precomputed_st_embeddings(dataset_name='FB15K_DB15K',ratio=0.2, side=None):
    save_dir = f"MMKG_emb/{dataset_name}/"
    if not os.path.exists(os.path.join(save_dir, "entity_ids.npy")):
        raise FileNotFoundError(f"Precomputed embeddings not found! Please run precompute_and_save_embeddings('{dataset_name}') first.")
    
    entity_ids = np.load(os.path.join(save_dir, "entity_ids.npy"))
    if side == 'N':
        st_embs = np.load(os.path.join(save_dir, f"structure_{ratio}_N.npy"))
    else:
        st_embs = np.load(os.path.join(save_dir, f"structure_{ratio}.npy"))

    # 构建字典：eid -> embedding
    st_dict = {eid: emb for eid, emb in zip(entity_ids, st_embs)}
    print(f"Precomputed embeddings loaded! ({len(entity_ids)} entities)")
    return st_dict

def load_precomputed_img_embeddings(dataset_name='FB15K_DB15K'):
    save_dir = f"MMKG_emb/{dataset_name}/"
    if not os.path.exists(os.path.join(save_dir, "entity_ids.npy")):
        raise FileNotFoundError(f"Precomputed embeddings not found! Please run precompute_and_save_embeddings('{dataset_name}') first.")
    
    entity_ids = np.load(os.path.join(save_dir, "entity_ids.npy"))
    img_embs = np.load(os.path.join(save_dir, "image_embs.npy"))
    img_dict = {eid: emb for eid, emb in zip(entity_ids, img_embs)}
    print(f"Precomputed embeddings loaded! ({len(entity_ids)} entities)")
    return img_dict


class CARE():
    def __init__(self, dataset='FB15K_DB15K', ratio=0.8, side=None, top_k=10):
        self.dataset = dataset
        self.ratio = ratio
        self.side = side
        self.top_k = top_k
        self.device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')

        self.loader = MMKG_info_loader(dataset=self.dataset, ratio=self.ratio)
        self.id_Name = self.loader.id_name
        self.Name_id = self.loader.name_id

        self.id_Attr = self.loader.id_attr
        self.id_Rel = self.loader.id_rel
        self.id_neighbor = self.loader.id_neighbor

        self.dev_pairs = self.dev_pair_load()
        self.dev_dict = self.dev_dict_load()
        self.train_pairs = self.train_pair_load()

        self.output_result = f"{self.dataset}-debug.txt"
        self.output(f"{'='*40}\n")
        self.output(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        self.output(f"dataset:{self.dataset}, ratio:{self.ratio}, side:{self.side}, topk:{self.top_k}\n")


        self.llm = OpenAI(
            api_key="your api key",
            base_url=" "
            )
        self.sim_matrix = self.load_similarity_matrix()
        self.candidates_matrix = self.get_candidates_matrix(self.sim_matrix, top_k=self.top_k)
        self.candidates_matrix += self.candidates_matrix.shape[0] 
        self.dev_candidates_matrix = self.get_dev_candidates_matrix(self.sim_matrix, top_k=self.top_k)
        if not os.path.exists(f"./MMKG_emb/{self.dataset}/entity_ids.npy"):
            print("Precomputing embeddings...")
            precompute_and_save_embeddings(self.dataset)
        self.name_emb_dict, self.rel_emb_dict, self.attr_emb_dict = load_precomputed_embeddings(self.dataset)
        self.st_emb_dict = load_precomputed_st_embeddings(self.dataset, self.ratio, self.side)
        self.img_emb_dict = load_precomputed_img_embeddings(self.dataset)
        self.st_model = SentenceTransformer('/data/LLMs/BAAI/bge-base-en-v1.5').to('cuda').eval()

    def dev_pair_load(self):
        filepath = f'../data/MMKG/seed{self.ratio}'
        filename = os.path.join(filepath, self.dataset.replace('_','-'), 'dev_ent_ids')
        dev_pair = []
        with open(filename, 'r') as f:
            for line in f:
                try:
                    e1, e2 = line.split()
                    dev_pair.append((int(e1), int(e2)))
                except:
                    break

        # dev_pair shuffle
        np.random.seed(123)
        np.random.shuffle(dev_pair)
        return dev_pair

    def dev_dict_load(self):
        filepath = f'../data/MMKG/seed{self.ratio}'
        filename = os.path.join(filepath, self.dataset.replace('_','-'), 'dev_ent_ids')
        dev_dict = {}
        with open(filename, 'r') as f:
            for line in f:
                try:
                    e1, e2 = line.split()
                    dev_dict[int(e1)] = int(e2)
                    dev_dict[int(e2)] = int(e1)
                except:
                    break

        return dev_dict

    def train_pair_load(self):
        filepath = f'../data/MMKG/seed{self.ratio}'
        filename = os.path.join(filepath, self.dataset.replace('_','-'), 'sup_ent_ids')
        train_pair = []
        with open(filename, 'r') as f:
            for line in f:
                try:
                    e1, e2 = line.split()
                    train_pair[int(e1)] = int(e2)
                    train_pair[int(e2)] = int(e1)
                except:
                    break
        return train_pair
    
    def train_pair_dict(self):
        filepath = f'../data/MMKG/seed{self.ratio}'
        filename = os.path.join(filepath, self.dataset.replace('_','-'), 'sup_ent_ids')
        train_pair = {}
        with open(filename, 'r') as f:
            for line in f:
                try:
                    e1, e2 = line.split()
                    train_pair.append((int(e1), int(e2)))
                except:
                    break
        return train_pair

    def load_similarity_matrix(self):
        if self.side is not None:
            sim_matrix_path = f'../data/MMKG/Sinkhorn_MMKG/Fuse_{self.dataset}_ratio{self.ratio}_total_ST_N.npy'
        else:
            sim_matrix_path = f'../data/MMKG/Sinkhorn_MMKG/Fuse_{self.dataset}_ratio{self.ratio}_total_ST.npy'
        sim_matrix = np.load(sim_matrix_path, allow_pickle=True)
        sim_matrix = (sim_matrix - sim_matrix.min()) / (sim_matrix.max() - sim_matrix.min())
        return sim_matrix

    def get_candidates_matrix(self, sim_matrix, top_k):
        candidates = np.argsort(-sim_matrix, axis=1)[:, :top_k]
        return candidates

    def get_dev_candidates_matrix(self, sim_matrix, top_k):
        row_indices, col_indices = zip(*self.dev_pairs)
        row_indices = list(row_indices)
        offset = self.candidates_matrix.shape[0]
        col_indices = [int(c) - offset for c in col_indices]
        candidates = {}

        sub_matrix = sim_matrix[np.ix_(row_indices, col_indices)]
        topk_local_indices = np.argsort(sub_matrix, axis=1)[:, -top_k:][:, ::-1]
        for i, local_row_idx in enumerate(topk_local_indices):
            original_row = row_indices[i]
            original_cols = [col_indices[idx] for idx in local_row_idx]
            candidates[original_row] = [int(c) + offset for c in original_cols]
            
        return candidates
     
    def compute_modality_entropy(self, q_entity, modality='attr'):
        import math
        from collections import Counter

        if modality == 'name':
            # name 是单个字符串，熵基于词级多样性
            text = self.id_Name.get(q_entity, '')
            if not text.strip():
                return 1.0  # 空 → 最大不确定
            words = text.lower().split()
            if len(words) <= 1:
                return 0.9 if words else 1.0
            counter = Counter(words)
            probs = [count / len(words) for count in counter.values()]
        
        elif modality == 'attr':
            items = self.id_Attr.get(q_entity, [])
            if not items:
                return 1.0
            counter = Counter(items)
            probs = [count / len(items) for count in counter.values()]
        
        elif modality == 'rel':
            items = self.id_Rel.get(q_entity, [])
            if not items:
                return 1.0
            counter = Counter(items)
            probs = [count / len(items) for count in counter.values()]
        
        elif modality == 'num':
            import re
            attr_text = ', '.join(self.id_Attr.get(q_entity, []))
            numbers = re.findall(r'\d+\.?\d*', attr_text)
            if not numbers:
                return 1.0
            counter = Counter(numbers)
            probs = [count / len(numbers) for count in counter.values()]
        
        else:
            raise ValueError("Unknown modality")

        entropy = -sum(p * math.log2(p) for p in probs if p > 0)
        max_entropy = math.log2(len(counter)) if len(counter) > 1 else 1.0
        normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
        return normalized_entropy  # [0, 1]，0=完全确定，1=最大不确定
        
    def acuracy_test(self, test_dict):
        hit1 = 0
        hit10 = 0
        mrr = 0

        for q, top10 in test_dict.items():
            golden = self.dev_dict[q]
            top10_ = top10[:10]

            if golden in top10_:
                hit10 += 1
                if golden == top10_[0]:
                    hit1 += 1
                rank = top10_.index(golden) + 1
                mrr += 1.0 / rank

        output_str = (
            f"  Hits@1: {hit1 / len(test_dict):.4f} ({hit1}/{len(test_dict)})\n"
            f"  Hits@10: {hit10 / len(test_dict):.4f} ({hit10}/{len(test_dict)})\n"
            f"  MRR: {mrr / len(test_dict):.4f}\n"
            )
        with open(self.output_result, "a", encoding="utf-8") as f:
            f.write(output_str)
                
    def output(self, output_str):
        with open(self.output_result, "a", encoding="utf-8") as f:
            f.write(output_str)

    def information_expansion(self, thred, amb_weight, max_k):
        self.ambiguous_thred = thred 
        self.amb_weight = amb_weight
        self.maxk = max_k
        self.output(f"amb_weight:{self.amb_weight}\n")
        self.output(f"max_k:{self.maxk}\n")
        self.output(f"ambiguous_thred:{self.ambiguous_thred}\n")

        self.train_pairs = self.train_pair_dict()
        self.has_aligned_top10 = {} # 1-to-top10
        # self.aligned_pair={} # 1-to-1 
        self.ambiguous_tuple_dict = {}
        not_aligned_ent1 = set()
        not_aligned_ent2 = set()

        for ent1, ent2 in self.dev_pairs:
            not_aligned_ent1.add(ent1)
            not_aligned_ent2.add(ent2)

        self.aligned_ent1 = set()
        self.aligned_ent2 = set()
        
        originial_align = {}
        for q_entity, true_e2 in tqdm(self.dev_pairs, desc="Evaluating original ranking"):
            candidates = self.dev_candidates_matrix[q_entity]
            originial_align[q_entity] = list(candidates)
        self.output("初始对齐分数:\n")
        self.acuracy_test(originial_align)
        for q_entity, true_e2 in tqdm(self.dev_pairs, desc="Evaluating reranking"):
            candidates = self.dev_candidates_matrix[q_entity]
            cad_ = [c - self.sim_matrix.shape[0] for c in candidates]
            sims = self.sim_matrix[q_entity][cad_]
            score = self.compute_sim_based_entropy(sims)
            if score < self.ambiguous_thred :
                self.has_aligned_top10[q_entity] = candidates

        for q_entity, true_e2 in tqdm(self.dev_pairs, desc="Evaluating reranking"):
            candidates = self.dev_candidates_matrix[q_entity]
            if candidates[0] == true_e2:
                self.has_aligned_top10[q_entity] = candidates
                self.aligned_ent1.add(q_entity)
                self.aligned_ent2.add(candidates[0])
                not_aligned_ent1.discard(q_entity)
                not_aligned_ent2.discard(true_e2)
            else:
                self.ambiguous_tuple_dict[q_entity] = candidates
                
        
        
        for q_entity in list(self.ambiguous_tuple_dict.keys()):
            candidates = self.ambiguous_tuple_dict[q_entity]
            rest_candidates = [c for c in candidates if c in not_aligned_ent2] 
            if not rest_candidates:
                self.ambiguous_tuple_dict[q_entity] = []
                continue
            if len(rest_candidates) == 1:
                target_c = rest_candidates[0]
                self.has_aligned_top10[q_entity] = rest_candidates
                self.aligned_ent1.add(q_entity)
                self.aligned_ent2.add(target_c)
                not_aligned_ent1.discard(q_entity)
                true_e2 = self.dev_dict[q_entity]
                if target_c == true_e2: #
                    not_aligned_ent2.discard(target_c)
                del self.ambiguous_tuple_dict[q_entity] 
                continue
        self.output("总准确度：\n")
        self.acuracy_test(self.ambiguous_tuple_dict | self.has_aligned_top10)

        pbar = tqdm(self.ambiguous_tuple_dict.items())
        recall_num = 0
        recall = 0
        for q, candi in self.ambiguous_tuple_dict.items():
            if self.dev_dict[q] in candi:
                recall += 1
        self.output(f"扩展前召回率：{recall}/{len(self.ambiguous_tuple_dict)}\n")

        for q_entity, candidate_list in pbar:
            rest_candidates = [c for c in candidate_list if c in not_aligned_ent2] 
            q_neighbors = self.id_neighbor.get(q_entity, [])
            expanded_neighbors = set()
            expanded_n2_neighbors = set()
            expanded_nn2_neighbors = set()
            expanded_nnn2_neighbors = set()
            for n1 in q_neighbors: 
                if n1 in self.train_pairs or n1 in self.aligned_ent1:
                    if n1 in self.train_pairs:
                        n2 = self.aligned_ent1[n1]
                    elif n1 in self.aligned_ent1:
                        n2 = self.has_aligned_top10[n1][0]
                    n2_neighbors = [nb for nb in self.id_neighbor.get(n2, []) 
                                if nb in not_aligned_ent2] 
                    for nn in n2_neighbors:
                        expanded_neighbors.add(nn)
                    for nn in n2_neighbors:
                        nn_neighbors = [
                            nb2 for nb2 in self.id_neighbor.get(nn, [])
                            if nb2 in not_aligned_ent2
                        ]
                        for nb2 in nn_neighbors:
                            expanded_neighbors.add(nb2)
            for n2 in rest_candidates:
                for nb in self.id_neighbor.get(n2, []):
                    if nb in not_aligned_ent2:
                        expanded_n2_neighbors.add(nb)
            for nn2 in expanded_n2_neighbors:
                for nb in self.id_neighbor.get(nn2, []):
                    if nb in not_aligned_ent2:
                        expanded_nn2_neighbors.add(nb)
            for nnn2 in expanded_nn2_neighbors:
                for nb in self.id_neighbor.get(nnn2, []):
                    if nb in not_aligned_ent2:
                        expanded_nnn2_neighbors.add(nb)
            combined = set(rest_candidates) | expanded_neighbors | expanded_n2_neighbors | expanded_nn2_neighbors | expanded_nnn2_neighbors

            scores = []
            for ent in combined:
                score = self.sim_matrix[q_entity, ent-self.candidates_matrix.shape[0]] 
                scores.append(score)
            combined_with_scores = list(zip(combined, scores))
            sorted_combined_with_scores = sorted(combined_with_scores, key=lambda x: x[1], reverse=True)
            
            candidate_expansion = [ent for ent, score in sorted_combined_with_scores]
            self.ambiguous_tuple_dict[q_entity] = candidate_expansion[:self.maxk]
        

        self.output("候选扩展后：总准确度：\n")
        self.acuracy_test(self.ambiguous_tuple_dict | self.has_aligned_top10)
        self.output(f"候选扩展召回率：{recall_num}/{len(self.ambiguous_tuple_dict)}\n")
        
        self.not_align_ent = not_aligned_ent1 | not_aligned_ent2

        self.type_expan_step1()
        self.type_name_desc_expan_with_llm_step2()
        self.expan_emb_load_gen()

        def dict_to_matrix(id_list, emb_dict):
            sample_emb = next(iter(emb_dict.values()))
            dim = sample_emb.shape[0]
            mat = np.zeros((len(id_list), dim))
            for i, eid in enumerate(id_list):
                mat[i] = emb_dict.get(eid, np.zeros(dim))
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            return mat / (norms + 1e-9)
    
        # src-emb
        src_ids = list(not_aligned_ent1)
        src_o_name_mat = dict_to_matrix(src_ids, self.name_emb_dict)
        src_name_mat = dict_to_matrix(src_ids, self.e_name_emb_dict)
        src_desc_mat = dict_to_matrix(src_ids, self.desc_emb_dict)
        src_type_mat = dict_to_matrix(src_ids, self.type_emb_dict)
        src_stu_mat = dict_to_matrix(src_ids, self.st_emb_dict) 
        src_img_mat = dict_to_matrix(src_ids, self.img_emb_dict)

        # tgt_emb
        tgt_ids = list(not_aligned_ent2)
        tgt_o_name_mat = dict_to_matrix(tgt_ids,self.name_emb_dict)
        tgt_name_mat = dict_to_matrix(tgt_ids, self.e_name_emb_dict)
        tgt_desc_mat = dict_to_matrix(tgt_ids, self.desc_emb_dict)
        tgt_type_mat = dict_to_matrix(tgt_ids, self.type_emb_dict)
        tgt_stu_mat = dict_to_matrix(tgt_ids, self.st_emb_dict) 
        tgt_img_mat = dict_to_matrix(tgt_ids, self.img_emb_dict)

        o_name_sim_mat = np.matmul(src_o_name_mat, tgt_o_name_mat.T)
        name_sim_mat = np.matmul(src_name_mat, tgt_name_mat.T)
        c_name_sim_mat = np.matmul(src_o_name_mat, tgt_name_mat.T) 
        desc_sim_mat = np.matmul(src_desc_mat, tgt_desc_mat.T)
        type_sim_mat = np.matmul(src_type_mat, tgt_type_mat.T)
        st_sim_mat = np.matmul(src_stu_mat, tgt_stu_mat.T)
        img_sim_mat = np.matmul(src_img_mat, tgt_img_mat.T)


        src_id_to_idx = {eid: i for i, eid in enumerate(src_ids)}
        tgt_id_to_idx = {eid: i for i, eid in enumerate(tgt_ids)}
        tgt_idx_to_id = {i: eid for i, eid in enumerate(tgt_ids)}
        for ent, candi_list in self.ambiguous_tuple_dict.items():
            if  ent not in src_id_to_idx:
                continue
            u_idx = src_id_to_idx[ent]
            if len(candi_list) < 20:
                if self.side == 'N':
                    combined_scores = (o_name_sim_mat[u_idx] + name_sim_mat[u_idx] + desc_sim_mat[u_idx] + type_sim_mat[u_idx] + st_sim_mat[u_idx])
                else:
                    combined_scores = (o_name_sim_mat[u_idx]  + desc_sim_mat[u_idx] + st_sim_mat[u_idx])

                sorted_indices = np.argsort(combined_scores)[::-1]
                for t_idx in sorted_indices:
                    t_id = tgt_idx_to_id[t_idx]
                    if t_id not in not_aligned_ent2:
                        continue
                    if t_id not in candi_list:
                        candi_list.append(t_id)
                    if len(candi_list) >= 20:
                        break
            candi_indices = [tgt_id_to_idx[c_id] for c_id in candi_list]
            sim_dict = {
                    'o_name': o_name_sim_mat[u_idx, candi_indices],
                    'e_name': name_sim_mat[u_idx, candi_indices],
                    'c_name': c_name_sim_mat[u_idx, candi_indices],
                    'desc': desc_sim_mat[u_idx, candi_indices],
                    'type': type_sim_mat[u_idx, candi_indices],
                    'st': st_sim_mat[u_idx, candi_indices],
                    'img': img_sim_mat[u_idx, candi_indices],
                }
            reranked_candidates, final_scores = self.expan_ambiguity_rerank2(ent, candi_list, sim_dict)
            self.ambiguous_tuple_dict[ent] = reranked_candidates[:10]
            if self.dev_dict[ent] == reranked_candidates[0]:
                not_aligned_ent2.discard(reranked_candidates[0])

        self.output("\nllm扩展后：模糊准确度为：\n")
        self.acuracy_test(self.ambiguous_tuple_dict)
        self.output("总准确度：\n")
        self.acuracy_test(self.ambiguous_tuple_dict | self.has_aligned_top10)
        
    def expan_sim_rerank(self, q_entity, candidates: list, sim_dict: dict):
        k = len(candidates)
        if k == 0: return [], []

        if self.side == 'N':
            o_name_sims = np.array(sim_dict['o_name'])
        e_name_sims = np.array(sim_dict['e_name'])
        desc_sims = np.array(sim_dict['desc'])
        type_sims = np.array(sim_dict['type'])
        st_sims = np.array(sim_dict['st'])
        img_sims = np.array(sim_dict['img'])

        final_scores = np.zeros(k)
        q_str = str(q_entity)
        
        def get_name_info(entity_id):
            eid_str = str(entity_id)
            origin = str(self.id_Name.get(entity_id, "")).strip()
            expan = str(self.name_expansion.get(eid_str, "")).strip()

            o_clean = origin.lower()
            e_clean = expan.lower()
            
            raw_texts = [o_clean, e_clean]
            name_forms = set()
            
            for text in raw_texts:
                if not text: continue
                text_fixed = text.replace('，', ',')
                parts = [p.strip() for p in text_fixed.split(',') if p.strip()]
                if len(parts) > 1:
                    name_forms.add(parts[0]) # 提取主体 a
                    name_forms.add(text_fixed) # 提取全名 a, b
                elif len(parts) == 1:
                    name_forms.add(parts[0])

            # 处理括号逻辑
            current_forms = list(name_forms)
            for form in current_forms:
                if '(' in form or '（' in form:
                    main_part = re.sub(r'[\(\（].*?[\)\）]', '', form).strip()
                    if main_part:
                        name_forms.add(main_part)
            
            valid_names = name_forms - {"", "none", "None", "null", "entity", "n/a"}
            return {
                'set': valid_names, 
                'origin': o_clean, 
                'expan': e_clean,
                'o_has_text': bool(origin),
                'e_has_text': bool(expan),
            }

        # --- 2. Query 端准备 ---
        q_info = get_name_info(q_entity)
        q_types = self.type_expansion.get(q_str, [])
        if isinstance(q_types, str):
            q_types = [t.strip().lower() for t in q_types.replace('，', ',').split(',') if t.strip()]
        q_type_set = set([str(t).lower() for t in q_types]) - {"", "entity", "none"}

        for i, c_id in enumerate(candidates):
            score = 0.0
            c_str = str(c_id)
            c_info = get_name_info(c_id)

            # A. 名称硬匹配层
            intersection = q_info['set'].intersection(c_info['set'])
            if len(intersection) > 0:
                score += 2
                if c_info['origin'] in q_info['set']:
                    score += 1.0 # 信心补偿分
                if c_info['expan'] in q_info['set']:
                    score += 1.0 # 信心补偿分
            
            # B. 语义相似度层
            elif q_info['o_has_text'] and c_info['o_has_text'] and self.side=='N' and o_name_sims[i] >= 0.7:
                score += o_name_sims[i] 

            elif q_info['e_has_text'] and c_info['e_has_text'] and e_name_sims[i] >= 0.7:
                score += e_name_sims[i] 

            # C. 类型交集层
            c_types = self.type_expansion.get(c_str, [])
            if isinstance(c_types, str):
                c_types = [t.strip().lower() for t in c_types.replace('，', ',').split(',') if t.strip()]
            c_type_set = set([str(t).lower() for t in c_types]) - {"", "entity", "none"}
            
            if len(q_type_set.intersection(c_type_set)) > 0:
                score += 1 

            # elif type_sims[i]> 0.8:
            #     score += type_sims[i] * 5.0 
            
            # D. Desc 语义层
            score += desc_sims[i] 

            score +=  st_sims[i] 

            score += img_sims[i] 

            # print(f"score:{score}")
            final_scores[i] = score

        sorted_idx = np.argsort(-final_scores)
        return [candidates[i] for i in sorted_idx], [final_scores[i] for i in sorted_idx]

    def compute_sim_based_entropy(self, sim_array):
        if sim_array is None or len(sim_array) == 0:
            return 1.0
        temp = 0.06
        scaled_sim = sim_array / temp
        exp_sim = np.exp(scaled_sim - np.max(scaled_sim))
        # exp_sim = np.exp(sim_array - np.max(sim_array))
        probs = exp_sim / (exp_sim.sum() + 1e-9)
        
        entropy = -np.sum(probs * np.log2(probs + 1e-9))
        max_entropy = np.log2(len(sim_array)) if len(sim_array) > 1 else 1.0
        return entropy / max_entropy

    def expan_ambiguity_rerank2(self, q_entity, candidates: list, sim_dict: dict):
        import numpy as np
        use_name = (self.side == 'N')
        k = len(candidates)
        M_max = 6 + (1 if use_name else 0) 
        
        modalities = {
            'o_name': np.array(sim_dict['o_name']) if use_name else None,
            'e_name': np.array(sim_dict['e_name']), 
            'c_name': np.array(sim_dict['c_name']), 
            'desc': np.array(sim_dict['desc']),
            'type': np.array(sim_dict['type']),
            'st': np.array(sim_dict['st']),
            # 'img': np.array(sim_dict['img'])
        }
        # self.output(f"模态有：{list(modalities.keys())}\n")


        # 静态权重：c_name 作为一个强有力的交叉验证项，权重建议与 e_name 持平
        static_weights = {
            'o_name': 1.2, 'e_name': 1.5, 'c_name': 1.5, 
            'desc': 0.8, 'type': 1, 'st': 0, 'img': 0.1
        }
        
        current_total_sim = np.zeros(k)
        evidences = []
        activated_modalities_per_candidate = np.zeros(k) 
        
        tau_m = 0.5
        def get_evidence(sim):
            return np.exp(np.tanh(sim / tau_m))

        # 预先准备候选侧的数据存在性集合，提升查询效率
        # 假设 self.name_expansion, self.id_Type 等是字典
        has_expan_name_set = set(self.name_expansion.keys())
        has_orig_name_set = set(self.id_Name.keys())
        has_desc_set = set(self.desc_expansion.keys())
        has_type_set = set(self.type_expansion.keys())
        has_st_set = set(self.id_neighbor.keys())

        for m, sim_array in modalities.items():
            if sim_array is None: continue
            
            # --- 1. 双向数据存在性检查 ---
            source_has = False
            target_has_mask = np.zeros(k, dtype=bool)

            if m == 'o_name':
                source_has = q_entity in has_orig_name_set
                target_has_mask = np.array([c in has_orig_name_set for c in candidates])
            elif m == 'e_name':
                source_has = str(q_entity) in has_expan_name_set
                target_has_mask = np.array([str(c) in has_expan_name_set for c in candidates])
            elif m == 'c_name':
                # 特殊逻辑：源实体原始名 vs 候选实体扩展名
                source_has = q_entity in has_orig_name_set
                target_has_mask = np.array([str(c) in has_expan_name_set for c in candidates])
            elif m == 'desc':
                source_has = str(q_entity) in has_desc_set
                target_has_mask = np.array([str(c) in has_desc_set for c in candidates])
            elif m == 'type':
                source_has = str(q_entity) in has_type_set
                target_has_mask = np.array([str(c) in has_type_set for c in candidates])
            elif m == 'st':
                source_has = q_entity in has_st_set
                target_has_mask = np.array([c in has_st_set for c in candidates])
            elif m == 'img':
                source_has = True
                target_has_mask = np.ones(k, dtype=bool)

            if not source_has: continue

            # --- 2. 证据计算 ---
            valid_mask = target_has_mask.astype(float)
            current_total_sim += static_weights.get(m, 1.0) * sim_array * valid_mask
            
            ent = self.compute_sim_based_entropy(sim_array)
            # print(m)
            # print(sim_array)
            # print(target_has_mask)
            # print(ent)
            
            quality_weight = 1.0 - ent 
            
            if quality_weight > 0.1:
                evidences.append(quality_weight * get_evidence(sim_array) * valid_mask)
                activated_modalities_per_candidate += valid_mask

        # --- 3. DST 模糊度计算 ---
        evidence_sum = np.sum(evidences, axis=0) if evidences else np.zeros(k)
        Q = evidence_sum + activated_modalities_per_candidate + 1.0
        belief = evidence_sum / Q
        
        # 模糊度由“未激活模态”和“信念缺失”共同决定
        uncertainty = (M_max - activated_modalities_per_candidate) / Q
        ambiguity = uncertainty + (1.0 - belief)

        # --- 4. 融合排序 ---
        def normalize(arr):
            rng = np.ptp(arr)
            return (arr - arr.min()) / rng if rng > 0 else np.zeros_like(arr)

        norm_original = normalize(current_total_sim)
        norm_amb_score = normalize(ambiguity.max() - ambiguity) 

        amb_weight = self.amb_weight
        final_score = (1 - amb_weight) * norm_original + amb_weight * norm_amb_score
        final_score_sorted = [final_score[i] for i in np.argsort(-final_score)]
        return [candidates[i] for i in np.argsort(-final_score)], final_score_sorted

    def desc_to_name(self, description):
        prompt = (
            f"Task: Identify the specific entity name from the provided description.\n"
            f"Description: '{description}'\n\n"
            "Rules:\n"
            "1. If you are highly confident about the entity identity, return the name.\n"
            "2. If the description is vague, generic, or insufficient to identify a unique person/entity, set 'name' to null.\n"
            "3. Respond ONLY with a JSON object: {\"name\": \"Entity Name\" or null}."
        )
        try:
            response = self.llm.chat.completions.create(
                model="claude-opus-4-5-20251101", 
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that outputs JSON."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"}, # 强制 JSON 输出 (需模型支持)
                temperature=0.1 # 降低随机性，保证稳定性
                )
            
            import re, json
            content = response.choices[0].message.content
            match = re.search(r'\{.*\}', content, re.DOTALL)
            if match:
                data = json.loads(match.group())
                name = data.get("name")
                if name and isinstance(name, str) and name.lower() != "null":
                    return name.strip()
        except Exception as e:
            print(f"Error inferring name from description: {e}")
        
        return None

    def attr_expan(self, entity):
        if entity in self.attr_expansion:
            return
        
        if entity not in self.id_neighbor.keys():
            return
        
        neighbor = self.id_neighbor[entity]
        if not neighbor:
            return
        
        new_neighbor = [c for c in neighbor if c in self.id_Attr.keys()]
        if not new_neighbor:
            return []
        
        def filter_rel(rlist):
            clean_rels = [r.split('--')[0].replace('_', ' ') for r in rlist]
            return ", ".join(list(set(clean_rels))) # 去重并用逗号分隔，更利于模型理解语义
        
        center_rel_str = filter_rel(self.id_Rel.get(entity, []))
        if not center_rel_str:
            return

        if not hasattr(self, 'st_model'):
            self.st_model = SentenceTransformer('/data/LLMs/BAAI/bge-base-en-v1.5').to('cuda').eval()

        neighbor_rel_strs = []
        valid_neighbors = []
        for c in new_neighbor:
            c_rel_list = self.id_Rel.get(c, [])
            if c_rel_list:
                neighbor_rel_strs.append(filter_rel(c_rel_list))
                valid_neighbors.append(c)

        if not neighbor_rel_strs:
            return
        
        with torch.no_grad():
            center_emb = self.st_model.encode(center_rel_str, convert_to_tensor=True)
            neighbor_embs = self.st_model.encode(neighbor_rel_strs, convert_to_tensor=True)
            scores = util.cos_sim(center_emb, neighbor_embs)[0]

        merged_attrs = set()
        threshold = 0.7
        for idx, score in enumerate(scores):
            if score > threshold:
                target_neighbor = valid_neighbors[idx]
                n_attrs = self.id_Attr.get(target_neighbor, [])
                for attr in n_attrs:
                    merged_attrs.add(attr.split('|||')[0])

        final_attrs = list(merged_attrs)
        if len(final_attrs):
            self.attr_expansion[str(entity)] = final_attrs 

    def type_expan_step1(self):
        # step1:提取出可提取的类型，以及生成类型约束集
        # 类型扩展
        self.type_expansion_path = f"Expansion/{self.dataset}/type_expansion.json"
        if os.path.exists(self.type_expansion_path):
            with open(self.type_expansion_path, 'r') as f:
                self.type_expansion = json.load(f)
        else:
            self.type_expansion = {}

        # initial_type_expan_count = len(self.type_expansion)

        # 类型约束集
        self.existing_global_types = set()
        self.type_txt_path = f"Expansion/{self.dataset}/type.txt"
        if os.path.exists(self.type_txt_path):
            with open(self.type_txt_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        self.existing_global_types.add(line.strip())

        self.global_type_stats = Counter()
        
        # 约束集为空/存在约束集 都先提取可提取类型的实体属性信息 对dev集合都进行处理
        row_indices, col_indices = zip(*self.dev_pairs)
        row_indices = list(row_indices)
        col_indices = list(col_indices)
        ent_id_list = row_indices + col_indices

        self.type_add_flag = False
        for ent_id in ent_id_list:
            self.generate_type_constraints(ent_id)

        if self.type_add_flag:
            os.makedirs(os.path.dirname(self.type_expansion_path), exist_ok=True)
            with open(self.type_expansion_path, 'w', encoding='utf-8') as f:
                json.dump(self.type_expansion, f, ensure_ascii=False, indent=4)
            self.output(f"[Update] 已更新 type_expansion.json\n")
        
        current_found_types = set(self.global_type_stats.keys())
        if not current_found_types.issubset(self.existing_global_types):
            new_types = current_found_types - self.existing_global_types
            if new_types: 
                with open(self.type_txt_path, 'a', encoding='utf-8') as f:
                    for t_name in new_types:
                        f.write(f"{t_name}\n")
                self.existing_global_types.update(new_types)
                self.output(f"[Update] 发现 {len(new_types)} 个新类型，已追加至 {self.type_txt_path}\n")

    def generate_type_constraints(self, entity):
        if entity not in self.id_Attr.keys():
            return
        
        attr_list = self.id_Attr[entity]
        if not attr_list or len(attr_list[0].split('|||')) != 2:
            return
        
        if '.' not in attr_list[0].split('|||')[0]:
            return
        
        local_type_counts = Counter()
        for attr in attr_list:
            attr_key = attr.split('|||')[0]
            main_type = attr_key.split('.')[0].lower()
            stop_types = {'common', 'base', 'type', 'user'}

            if main_type == 'time':
                main_type = attr_key.split('.')[1].lower()

            if main_type not in stop_types:
                local_type_counts[main_type] += 1

        if not local_type_counts:
            return
        
        top_types = [t[0] for t in local_type_counts.most_common(2)]
        if str(entity) in self.type_expansion:
            current_types = self.type_expansion[str(entity)]
            if isinstance(current_types, str):
                current_types = [current_types]
            combined_type_set = set(current_types) | set(top_types)
            if len(combined_type_set) > len(current_types):
                self.type_expansion[str(entity)] = list(combined_type_set)
                self.type_add_flag = True
        else:
            self.type_expansion[str(entity)] = top_types
            self.type_add_flag = True

        for t in top_types:
            self.global_type_stats[t] += 1

    def Type_consistent_Aug(self, entity):
        relation_list = self.id_Rel[entity]
        print(relation_list)
        print(self.id_neighbor[entity])

        def relation_list_to_dict(rel_list):
            rel_dict = {}
            for rel in rel_list:
                rel_, ent_name = rel.split('--')
                if ent_name in self.Name_id.keys():
                    for nid in self.Name_id[ent_name]:
                        if entity in self.id_neighbor.keys():
                            if nid in self.id_neighbor[entity]:
                                rel_dict[nid] = rel_
                            
            return rel_dict
        
        relation_dict = relation_list_to_dict(relation_list)
        print(relation_dict)
        exit(0)
        equal_entity_list = self.equal_by_type(entity, relation_dict)
        output = []
        if len(equal_entity_list):
            for ee in equal_entity_list:
                ee_attr_list = self.id_Attr[ee]
                output.append(ee_attr_list)
        else:
            output = []
        return output
    
    def equal_by_type(self, entity, relation_dict):
        equal_entities = []
        for neighbor, rel in relation_dict.items():
            if self.is_type_consistent(entity, neighbor, rel):
                equal_entities.append(neighbor)

        return equal_entities

    def type_name_desc_expan_with_llm_step2(self):
        # 加载约束集
        self.existing_global_types = set()
        self.type_txt_path = f"Expansion/{self.dataset}/type.txt"
        if os.path.exists(self.type_txt_path):
            with open(self.type_txt_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        self.existing_global_types.add(line.strip())
        if not len(self.existing_global_types):
            self.type_expan_step1()

        # 加载已有的type_expansion
        self.type_expansion_path = f"Expansion/{self.dataset}/type_expansion.json"
        if os.path.exists(self.type_expansion_path):
            with open(self.type_expansion_path, 'r') as f:
                self.type_expansion = json.load(f)
        else:
            self.type_expansion = {}
        initial_type_expan_count = len(self.type_expansion)
        if not initial_type_expan_count:
            self.type_expan_step1()
        initial_type_expan_count = len(self.type_expansion)

        # name扩展加载
        self.name_expansion_path = f"Expansion/{self.dataset}/name_expansion.json"
        if os.path.exists(self.name_expansion_path):
            with open(self.name_expansion_path, 'r') as f:
                self.name_expansion = json.load(f)
        else:
            self.name_expansion = {}
        initial_name_expan_count = len(self.name_expansion)

        # 描述扩展加载
        self.desc_expansion_path = f"Expansion/{self.dataset}/desc_expansion.json"
        if os.path.exists(self.desc_expansion_path):
            with open(self.desc_expansion_path, 'r') as f:
                self.desc_expansion = json.load(f)
        else:
            self.desc_expansion = {}
        initial_desc_expan_count = len(self.desc_expansion)

        total_entities_processed = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        grand_total_cost = 0.0

        pbar = tqdm(self.not_align_ent, desc="Extending Entities", unit="ent")
        self.output(f"模糊实体数：{len(self.not_align_ent)}\n")
        for entity_id in pbar:
            if str(entity_id) in self.desc_expansion.keys(): # 之前生成过
                continue
            attrs = self.id_Attr.get(entity_id, [])
            rels = self.id_Rel.get(entity_id, [])
            if (len(attrs)==0) and (len(rels)==0):
                continue
            
            if len(attrs):
                clean_attrs = ''.join(attrs)
            if len(rels):
                clean_rels = ''.join(rels)

            constraints_str = ", ".join(self.existing_global_types)
            origin_name_info = ""
            if self.side == 'N' and entity_id in self.id_Name:
                name_val = self.id_Name[entity_id]
                if name_val:
                    origin_name_info = f"\n- Original Identity: {name_val}"

            prompt = f"""
                        Task: Generate a high-confidence JSON entity profile.

                        [Data]{origin_name_info}
                        - Attributes: {clean_attrs}
                        - Relations: {clean_rels}

                        [Strict Extraction Rules]
                        1. **Name Determination**: 
                        - Extract ONLY if an explicit identifier exists (name/label/title) OR logical evidence uniquely pinpoints one entity (e.g., "Capital of France").
                        - If aliases exist, return the top 2 most common: "Primary (Alias)".
                        - SET "name": null if the identity is generic, vague, or not 100% certain.
                        2. **Type Selection**: 
                        - Identify ALL applicable categories from: [{constraints_str}].
                        - If multiple specific categories apply, return them as a list.
                        - If no match, use a single-word general category.
                        3. **Description**: Concise, factual summary of provided data.

                        Constraint: If unsure about "name", honesty (null) is prioritized over guessing.

                        [Output Format]
                        Return ONLY a JSON object: {{"name": "...", "type": ["type1", "type2"], "description": "..."}}
                        """

            try:
                response = self.llm.chat.completions.create(
                model="claude-opus-4-5-20251101", 
                # model = "DeepSeek-V3.2",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that outputs JSON."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"}, # 强制 JSON 输出 (需模型支持)
                temperature=0.1 # 降低随机性，保证稳定性
                )

                usage = response.usage
                prompt_tokens = usage.prompt_tokens        # 输入 token 数
                completion_tokens = usage.completion_tokens # 输出 token 数

                INPUT_PRICE_PER_M = 25
                OUTPUT_PRICE_PER_M = 125
                # INPUT_PRICE_PER_M = 1.58
                # OUTPUT_PRICE_PER_M = 2.37

                current_cost = (prompt_tokens / 1e6 * INPUT_PRICE_PER_M) + (completion_tokens / 1e6 * OUTPUT_PRICE_PER_M)
                total_entities_processed += 1
                total_prompt_tokens += prompt_tokens
                total_completion_tokens += completion_tokens
                grand_total_cost += current_cost

                content = response.choices[0].message.content
                
                json_str = re.search(r'\{.*\}', content, re.DOTALL).group()
                result = json.loads(json_str)

                name_val = str(result.get('name', '')).lower()
                if name_val not in ['none', 'null', 'None', 'Null']:
                    self.name_expansion[str(entity_id)] = result['name']
                
                new_types = result.get('type', [])
                if isinstance(new_types, str):
                    new_types = [new_types] # 统一转为 list
                new_types = [t.strip().lower() for t in new_types if t and str(t).lower() not in ['none', 'null']]
                current_types = self.type_expansion.get(str(entity_id), [])
                if isinstance(current_types, str):
                    current_types = [current_types]
                combined_type_set = set(current_types) | set(new_types)
                self.type_expansion[str(entity_id)] = list(combined_type_set)
                
                self.desc_expansion[str(entity_id)] = result['description']
            
            except Exception as e:
                self.output(f"Error calling LLMs for entity {entity_id}: {e}")
        
        if len(self.desc_expansion) > initial_desc_expan_count:
            os.makedirs(os.path.dirname(self.desc_expansion_path), exist_ok=True)
            with open(self.desc_expansion_path, 'w', encoding='utf-8') as f:
                json.dump(self.desc_expansion, f, ensure_ascii=False, indent=4)
            self.output(f"[Update] 已更新 desc_expansion.json, 新增 {len(self.desc_expansion) - initial_desc_expan_count} 个实体\n")

        if len(self.name_expansion) > initial_name_expan_count:
            os.makedirs(os.path.dirname(self.name_expansion_path), exist_ok=True)
            with open(self.name_expansion_path, 'w', encoding='utf-8') as f:
                json.dump(self.name_expansion, f, ensure_ascii=False, indent=4)
            self.output(f"[Update] 已更新 name_expansion.json, 新增 {len(self.name_expansion) - initial_name_expan_count} 个实体\n")

        if len(self.type_expansion) > initial_type_expan_count:
            os.makedirs(os.path.dirname(self.type_expansion_path), exist_ok=True)
            with open(self.type_expansion_path, 'w', encoding='utf-8') as f:
                json.dump(self.type_expansion, f, ensure_ascii=False, indent=4)
            self.output(f"[Update] 已更新 type_expansion.json, 新增 {len(self.type_expansion) - initial_type_expan_count} 个实体\n")

        if total_entities_processed > 0:
            avg_prompt = total_prompt_tokens / total_entities_processed
            avg_completion = total_completion_tokens / total_entities_processed
            avg_cost = grand_total_cost / total_entities_processed
            self.output("\n" + "$"*30)
            self.output("[LLM 扩展任务统计报告]\n")
            self.output(f"成功处理实体数: {total_entities_processed}")
            self.output(f"平均输入 Tokens: {avg_prompt:.2f}")
            self.output(f"平均输出 Tokens: {avg_completion:.2f}")
            self.output(f"平均每个实体费用: ￥{avg_cost:.6f}")
            self.output(f"本次任务总费用: ￥{grand_total_cost:.4f}")
            self.output("$"*30 + "\n")
            
    def expan_emb_load_gen(self):
        expan_emb_dir = f"Expan_emb/{self.dataset}/"
        os.makedirs(expan_emb_dir, exist_ok=True)
        
        paths = {
            "name": os.path.join(expan_emb_dir, "name_emb.pkl"),
            "desc": os.path.join(expan_emb_dir, "desc_emb.pkl"),
            "type": os.path.join(expan_emb_dir, "type_emb.pkl")
        }

        self.e_name_emb_dict = {}
        self.desc_emb_dict = {}
        self.type_emb_dict = {}

        to_process_ids = [eid for eid in self.not_align_ent if eid not in self.e_name_emb_dict]
        if not to_process_ids:
            self.output("所有实体均已有缓存，跳过编码阶段。\n")
            return

        names_list = []
        descs_list = []
        types_list = []

        pbar_prep = tqdm(to_process_ids, desc="Expan infor embed", unit="ent")
        for ent_id in pbar_prep:
            name_o = ""
            if self.side is not None:
                name_o = self.id_Name.get(name_o, "")
            
            eid_str = str(ent_id)
            name_e = self.name_expansion.get(eid_str, "")
            names_list.append(f"{name_e}".strip())
            descs_list.append(self.desc_expansion.get(eid_str, ""))

            type_data = self.type_expansion.get(eid_str, "Entity")
            if isinstance(type_data, list):
                type_val = " ".join([str(t) for t in type_data if t])
            else:
                type_val = str(type_data)
            if not type_val.strip():
                type_val = ""
            types_list.append(type_val)

        self.output(f"开始并行编码 {len(to_process_ids)} 个实体的三项特征...\n")
        name_embs = self.st_model.encode(names_list, batch_size=256, show_progress_bar=True)
        desc_embs = self.st_model.encode(descs_list, batch_size=128, show_progress_bar=True)
        type_embs = self.st_model.encode(types_list, batch_size=256, show_progress_bar=True)


        for i, ent_id in enumerate(to_process_ids):
            self.e_name_emb_dict[ent_id] = name_embs[i]
            self.desc_emb_dict[ent_id] = desc_embs[i]
            self.type_emb_dict[ent_id] = type_embs[i]

        storage_configs = {
            "name": self.e_name_emb_dict,
            "desc": self.desc_emb_dict,
            "type": self.type_emb_dict
        }

        for key, data in storage_configs.items():
            save_path = paths[key]
            try:
                with open(save_path, 'wb') as f:
                    pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
                self.output(f"成功保存字典至: {save_path}\n")
            except Exception as e:
                self.output(f"保存 {save_path} 失败: {e}\n")

for mk in [20]:
    for ii in [0.003]:
        print(f"\n\n===== Amb_weight: {ii} =====\n")
        tester = CARE(dataset='FB15K_DB15K', ratio=0.2, side=None, top_k=15)
        tester.information_expansion(thred=ii, amb_weight=0.9, max_k=mk)

        tester = CARE(dataset='FB15K_YAGO15K', ratio=0.2, side=None, top_k=15)
        tester.information_expansion(thred=ii, amb_weight=0.99, max_k=mk)








