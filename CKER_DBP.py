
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

class DBP_info_loader:
    def __init__(self, dataset):
        self.dataset = dataset
        self.aligned_pair_list = None
        self.unaligned_kg1_ent = None
        self.unaligned_kg2_ent = None

        self.index_1, self.index_2 = self.load_index(dataset)
        self.r_index_1, self.r_index_2 = self.load_reverse_index()

        self.id_neighbor = self.neighbor_load()
        self.id_o_Name = self.orilang_name_load() 
        self.id_t_Name = self.name_load() 
        self.Name_id = self.Name_Id() 
        self.id_rel = self.rel_load()
        self.id_attr = self.attr_load()

    def load_index(self, dataset):
        # load_index1
        index_1 = {}
        with open('../data/DBP15K/DBP_1/{}/index_1'.format(dataset), 'r') as f:
            for line in f:
                line = line.strip()
                ent_id, ent_index = line.split('\t')
                index_1[int(ent_id)] = int(ent_index)
        # load_index2
        index_2 = {}
        with open('../data/DBP15K/DBP_1/{}/index_2'.format(dataset), 'r') as f:
            for line in f:
                line = line.strip()
                ent_id, ent_index = line.split('\t')
                index_2[int(ent_id)] = int(ent_index)
        return index_1, index_2
    
    def orilang_name_load(self):
        id_name = {}
        source_lang = self.dataset.split('_')[0]
        with open(f'../data/DBP15K/DBP_1/{self.dataset}/ent_ids_1', 'r') as f:
            for line in f:
                id_1, ol_name = line.strip().split('\t')
                id_name[int(id_1)] = ol_name.replace(f'http://{source_lang}.dbpedia.org/resource/', '')
                # print(id_name)
                # exit(0)

        with open(f'../data//DBP15K/DBP_1/{self.dataset}/ent_ids_2', 'r') as f:
            for line in f:
                id_1, ol_name = line.strip().split('\t')
                id_name[int(id_1)] = ol_name.replace(f'http://dbpedia.org/resource/', '')
        return id_name
    
    def name_load(self):
        json_path = r'../data/DBP15K/translated_ent_name/dbp_{}.json'.format(self.dataset)
        with open(json_path, 'r', encoding='utf-8') as file:
            data = json.load(file)
        id_name = {}
        for i in range(len(data)):
            id_name[data[i][0]] = ' '.join(data[i][1])

        new_name_dir = {}
        for k in id_name.keys():
            if int(k) in self.index_1.keys():
                new_k = self.index_1[int(k)]
            elif int(k) in self.index_2:
                new_k = self.index_2[int(k)]
            else:
                print('error')
            new_name_dir[int(new_k)] = id_name[k]
        return new_name_dir
    
    def neighbor_load(self):
        triple1_path =  f"../data/DBP15K/DBP_1/{self.dataset}/triples_1"
        triple2_path = f"../data/DBP15K/DBP_1/{self.dataset}/triples_2"

        def trip_load(path):
            trip_dic = {}
            with open(path,'r') as f:
                for line in f:
                    ent1, _, ent2 = line.strip().split('\t')
                    if ent1 not in trip_dic.keys():
                        trip_dic[int(ent1)] = [int(ent2)]
                    else:
                        trip_dic[int(ent1)].append(int(ent2))
            return trip_dic
        
        trip_1_dic = trip_load(triple1_path)
        trip_2_dic = trip_load(triple2_path)

        trip_dic = trip_1_dic | trip_2_dic

        return trip_dic

    def rel_load(self):
        s_d, t_d = self.dataset.split('_')
        rel_path_1 = f"../data/DBP15K/dbpdata/DBP15k/{self.dataset}/{s_d}_rel_triples"
        rel_path_2 = f"../data/DBP15K/dbpdata/DBP15k/{self.dataset}/{t_d}_rel_triples"

        def rel_ent2_load(path):
            Id_rel = {}
            with open(path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        subject = parts[0].strip('<>').split('/')[-1]
                        predicate = parts[1].strip('<>').split('/')[-1]
                        obj = parts[2].strip('<>').split('/')[-1]
                        ent1_id = self.Name_id[subject]
                        if ent1_id not in Id_rel.keys():
                            Id_rel[ent1_id] = [f"{predicate}->{obj}"]
                        else:
                            Id_rel[ent1_id].append(f"{predicate}->{obj}")
            return Id_rel
            
        s_d_rel_list = rel_ent2_load(rel_path_1)  #[ent_id:{ent_name: rel_name}]
        t_d_rel_list = rel_ent2_load(rel_path_2)

        rel_list = s_d_rel_list | t_d_rel_list

        return rel_list

    def Name_Id(self):
        Name_id = {}
        with open(f'../data//DBP15K/DBP_1/{self.dataset}/ent_ids_1', 'r') as f:
            for line in f:
                id_1, ol_name = line.strip().split('\t')
                Name_id[ol_name.split('/')[-1]] = int(id_1)
                # if ol_name.split('/')[-1] == '横浜国際総合競技場':
            #         print('chuxian')
            #         exit(0)
            # print('meichuxian')
            # exit(0)

        with open(f'../data//DBP15K/DBP_1/{self.dataset}/ent_ids_2', 'r') as f:
            for line in f:
                id_2, ol_name = line.strip().split('\t')
                Name_id[ol_name.split('/')[-1]] = int(id_2)
        return Name_id

    def safe_extract(self,line):
        line = line.strip()
        try:
            subject = line[line.find('<')+1 : line.find('>')]
            remaining = line[line.find('>')+1:].strip()
            predicate = remaining[remaining.find('<')+1 : remaining.find('>')]
            value = line[line.find('"')+1 : line.rfind('"')]
            entity_name = subject.split('/')[-1]
            attr_name = predicate.split('/')[-1]

            return entity_name, attr_name, value
        except:
            return None
    
    def attr_load(self):
        id_attr = {}
        s_d, t_d = self.dataset.split('_')
        attr_path_1 = f"../data/DBP15K/dbpdata/DBP15k/{self.dataset}/{s_d}_att_triples"
        attr_path_2 = f"../data/DBP15K/dbpdata/DBP15k/{self.dataset}/{t_d}_att_triples"
        with open(attr_path_1, 'r') as f:
            for line in f:
                safe_extract_content = self.safe_extract(line)   
                if safe_extract_content is None:
                    continue
                else:
                    ent_n, att, att_v = safe_extract_content
                    ent1_id = self.Name_id[ent_n]
                    if ent1_id not in id_attr.keys():
                        id_attr[ent1_id] = [f'{att}|||{att_v}']
                    else:
                        id_attr[ent1_id].append(f'{att}|||{att_v}')
                    
        with open(attr_path_2, 'r') as f:
            for line in f:
                safe_extract_content = self.safe_extract(line)   
                if safe_extract_content is None:
                    continue
                else:
                    ent_n, att, att_v = safe_extract_content
                    ent1_id = self.Name_id[ent_n]
                    if ent1_id not in id_attr.keys():
                        id_attr[ent1_id] = [f'{att}|||{att_v}']
                    else:
                        id_attr[ent1_id].append(f'{att}|||{att_v}')
        return id_attr

    def load_reverse_index(self):
        # load_index1
        r_index_1 = {}
        with open('../data/DBP15K/DBP_1/{}/index_1'.format(self.dataset), 'r') as f:
            for line in f:
                line = line.strip()
                ent_id, ent_index = line.split('\t')
                r_index_1[int(ent_index)] = int(ent_id)
        # load_index2
        r_index_2 = {}
        with open('../data/DBP15K/DBP_1/{}/index_2'.format(self.dataset), 'r') as f:
            for line in f:
                line = line.strip()
                ent_id, ent_index = line.split('\t')
                r_index_2[int(ent_index)] = int(ent_id)
        return r_index_1, r_index_2

def precompute_and_save_embeddings(dataset_name='zh_en'):
    dataset = DBP_info_loader(dataset=dataset_name)
    print(f"Loaded {len(dataset.id_o_Name)} entities")

    all_ids = sorted(set(dataset.id_o_Name.keys()) | set(dataset.id_rel.keys()) | set(dataset.id_attr.keys()))
    print(f"Total unique entities: {len(all_ids)}")

    o_name_texts = []
    t_name_texts = []
    rel_texts = []
    attr_texts = []

    for eid in all_ids:
        # name
        o_name = dataset.id_o_Name.get(eid, '')
        o_name_texts.append(o_name)

        t_name = dataset.id_t_Name.get(eid, '')
        t_name_texts.append(t_name)

        # rel
        rel_list = dataset.id_rel.get(eid, [])
        rel_text = ', '.join(rel_list) if rel_list else ''
        rel_texts.append(rel_text)

        # attr
        attr_list = dataset.id_attr.get(eid, [])
        attr_texts.append(', '.join(attr_list))  # 直接 join，与你原来代码一致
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

    print("Encoding o_name...")
    o_name_embs = encode_texts(o_name_texts, "Encoding o_name")
    print("Encoding t_name...")
    t_name_embs = encode_texts(t_name_texts, "Encoding t_name")
    print("Encoding rel...")
    rel_embs = encode_texts(rel_texts, "Encoding rel")
    print("Encoding attr...")
    attr_embs = encode_texts(attr_texts, "Encoding attr")
    save_dir = f"DBP_emb/{dataset_name}/"
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, "entity_ids.npy"), np.array(all_ids))
    np.save(os.path.join(save_dir, "o_name_embs.npy"), o_name_embs.astype(np.float16))   # 节省空间
    np.save(os.path.join(save_dir, "t_name_embs.npy"), t_name_embs.astype(np.float16))   # 节省空间
    np.save(os.path.join(save_dir, "rel_embs.npy"), rel_embs.astype(np.float16))
    np.save(os.path.join(save_dir, "attr_embs.npy"), attr_embs.astype(np.float16))
    print(f"\nAll embeddings saved successfully!")
    print(f"Path: {save_dir}")
    print(f"Example: entity 0 o_name embedding shape: {o_name_embs[all_ids.index(0)].shape if 0 in all_ids else 'N/A'}")


def precompute_and_save_image_embedding(dataset_name='zh_en'):
    dataset = DBP_info_loader(dataset=dataset_name)

    save_dir = f"DBP_emb/{dataset_name}/"
    if not os.path.exists(os.path.join(save_dir, "entity_ids.npy")):
        raise FileNotFoundError(f"Precomputed embeddings not found! Please run precompute_and_save_image_embedding('{dataset_name}') first.")
    
    def pkl_load(dataset):
        with open(f'../data/DBP15K/pkls/{dataset}_GA_id_img_feature_dict.pkl', 'rb') as f:
            image_emb_dic = pickle.load(f)
        return image_emb_dic
    image_emb_dic = pkl_load(dataset_name)
    entity_ids = np.load(os.path.join(save_dir, "entity_ids.npy"))
    img_dict = {}
    dataset.r_index_1, dataset.r_index_2
    for eid in entity_ids:
        if eid in dataset.r_index_1.keys():
            img_dict[eid] = image_emb_dic.get(dataset.r_index_1[eid], None)
        elif eid in dataset.r_index_2.keys():
            img_dict[eid] = image_emb_dic.get(dataset.r_index_2[eid], None)


    first_valid_emb = next(emb for emb in img_dict.values() if emb is not None)
    dim = first_valid_emb.shape[0]
    img_embs_list = [
            img_dict[eid] if img_dict.get(eid) is not None 
            else np.zeros(dim) 
            for eid in entity_ids
            ]
    image_embs = np.array(img_embs_list)
    save_path = f"DBP_emb/{dataset_name}"
    np.save(f"{save_path}/image_embs.npy", image_embs.astype(np.float32))
    print(f"Success! Saved image_embs.npy with shape {image_embs.shape}")
    
def load_precomputed_embeddings(dataset_name='zh_en'):
    save_dir = f"DBP_emb/{dataset_name}/"
    if not os.path.exists(os.path.join(save_dir, "entity_ids.npy")):
        raise FileNotFoundError(f"Precomputed embeddings not found! Please run precompute_and_save_embeddings('{dataset_name}') first.")
    
    entity_ids = np.load(os.path.join(save_dir, "entity_ids.npy"))
    o_name_embs = np.load(os.path.join(save_dir, "o_name_embs.npy"))
    t_name_embs = np.load(os.path.join(save_dir, "t_name_embs.npy"))
    rel_embs = np.load(os.path.join(save_dir, "rel_embs.npy"))
    attr_embs = np.load(os.path.join(save_dir, "attr_embs.npy"))

    # 构建字典：eid -> embedding
    o_name_dict = {eid: emb for eid, emb in zip(entity_ids, o_name_embs)}
    t_name_dict = {eid: emb for eid, emb in zip(entity_ids, t_name_embs)}
    rel_dict  = {eid: emb for eid, emb in zip(entity_ids, rel_embs)}
    attr_dict = {eid: emb for eid, emb in zip(entity_ids, attr_embs)}

    print(f"Precomputed embeddings loaded! ({len(entity_ids)} entities)")
    return o_name_dict, t_name_dict, rel_dict, attr_dict


def load_precomputed_img_embeddings(dataset_name='zh_en'):
    save_dir = f"DBP_emb/{dataset_name}/"
    if not os.path.exists(os.path.join(save_dir, "entity_ids.npy")):
        raise FileNotFoundError(f"Precomputed embeddings not found! Please run precompute_and_save_embeddings('{dataset_name}') first.")
    
    entity_ids = np.load(os.path.join(save_dir, "entity_ids.npy"))
    img_embs = np.load(os.path.join(save_dir, "image_embs.npy"))
    img_dict = {eid: emb for eid, emb in zip(entity_ids, img_embs)}
    print(f"Precomputed embeddings loaded! ({len(entity_ids)} entities)")
    return img_dict


class CARE():
    def __init__(self, dataset='zh_en', side=None, top_k=10):
        self.dataset = dataset
        self.side = side
        self.top_k = top_k
        self.device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')

        self.loader = DBP_info_loader(dataset=self.dataset)
        self.id_o_Name = self.loader.id_o_Name
        self.id_t_Name = self.loader.id_t_Name

        self.Name_id = self.loader.Name_id

        self.id_Attr = self.loader.id_attr
        self.id_Rel = self.loader.id_rel
        self.id_neighbor = self.loader.id_neighbor

        self.dev_pairs = self.dev_pair_load()
        self.dev_dict = self.dev_dict_load()

        self.output_result = f"{self.dataset}-debug.txt"
        self.output(f"{'='*40}\n")
        self.output(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        self.output(f"dataset:{self.dataset}, side:{self.side}, topk:{self.top_k}\n")

        self.llm = OpenAI(
            api_key="your_api_key_here",
            base_url=""
            )
        self.sim_matrix = self.load_similarity_matrix()
        self.candidates_matrix = self.get_candidates_matrix(self.sim_matrix, top_k=self.top_k)
        self.candidates_matrix += self.candidates_matrix.shape[0] 

        self.dev_candidates_matrix = self.get_dev_candidates_matrix(self.sim_matrix, top_k=self.top_k)
        if not os.path.exists(f"./DBP_emb/{self.dataset}/entity_ids.npy"):
            print("Precomputing embeddings...")
            precompute_and_save_embeddings(self.dataset)
        self.o_name_emb_dict,self.t_name_emb_dict, self.rel_emb_dict, self.attr_emb_dict = load_precomputed_embeddings(self.dataset)
        self.img_emb_dict = load_precomputed_img_embeddings(self.dataset)
        self.st_model = SentenceTransformer('/data/LLMs/BAAI/bge-base-en-v1.5').to('cuda').eval()
    def dev_pair_load(self):
        filepath = f'../data/DBP15K/DBP_1/'
        filename = os.path.join(filepath, self.dataset, 'ill_ent_ids')
        dev_pair = []
        with open(filename, 'r') as f:
            for line in f:
                try:
                    e1, e2 = line.split()
                    dev_pair.append((int(e1), int(e2)))
                except:
                    break
        np.random.seed(123)
        np.random.shuffle(dev_pair)
        return dev_pair

    def dev_dict_load(self):
        filepath = f'../data/DBP15K/DBP_1/'
        filename = os.path.join(filepath, self.dataset, 'ill_ent_ids')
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
            sim_matrix_path = f'../data/DBP15K/DBP_fuse/Fuse_{self.dataset}_N.npy'
        else:
            sim_matrix_path = f'../data/DBP15K/DBP_fuse/Fuse_{self.dataset}.npy'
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

    def information_expansion(self, thred):
        self.amb_weight = thred
        self.output(f"- Ambiguity Weight: {self.amb_weight:.4f}\n")
        self.ambiguous_thred = thred # 默认0.7
        self.has_aligned_top10 = {} # 1-to-top10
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
            if candidates[0] == true_e2:
                self.has_aligned_top10[q_entity] = candidates
                self.aligned_ent1.add(q_entity)
                self.aligned_ent2.add(candidates[0])
                not_aligned_ent1.discard(q_entity)
                not_aligned_ent2.discard(candidates[0])
            else:
                self.ambiguous_tuple_dict[q_entity] = candidates

        self.output(f"已对齐实体：{len(self.aligned_ent1)}\n")
        self.output(f"ambigous 实体：{len(self.ambiguous_tuple_dict.keys())}\n")
        self.output("分配对齐的：\n")
        self.acuracy_test(self.has_aligned_top10)
        self.output("模糊对齐的：\n")
        self.acuracy_test(self.ambiguous_tuple_dict)
        self.output("总准确度：\n")
        self.acuracy_test(self.ambiguous_tuple_dict | self.has_aligned_top10)

        pbar = tqdm(self.ambiguous_tuple_dict.items())
        for q_entity, candidate_list in pbar:
            rest_candidates = [c for c in candidate_list if c in not_aligned_ent2] # 仅约束在测试集之内
            q_neighbors = self.id_neighbor.get(q_entity, [])
            expanded_neighbors = set()
            expanded_n2_neighbors = set()
            for n1 in q_neighbors: 
                if n1 in self.aligned_ent1:
                    if n1 in self.aligned_ent1:
                        n2 = self.has_aligned_top10[n1][0]
                    n2_neighbors = [nb for nb in self.id_neighbor.get(n2, []) 
                                if nb in not_aligned_ent2] # 仅约束在测试集之内
                    
                    for nn in n2_neighbors:
                        expanded_neighbors.add(nn)
            for n2 in rest_candidates:
                for nb in self.id_neighbor.get(n2, []):
                    if nb in not_aligned_ent2:
                        expanded_n2_neighbors.add(nb)
            expanded_nn2_neighbors = set()
            for nn2 in expanded_n2_neighbors:
                for nb in self.id_neighbor.get(nn2, []):
                    if nb in not_aligned_ent2:
                        expanded_nn2_neighbors.add(nb)  
            combined = set(rest_candidates) | expanded_neighbors | expanded_n2_neighbors | expanded_nn2_neighbors
            scores = []
            for ent in combined:
                score = self.sim_matrix[q_entity, ent-self.candidates_matrix.shape[0]] 
                scores.append(score)
            combined_with_scores = list(zip(combined, scores))
            sorted_combined_with_scores = sorted(combined_with_scores, key=lambda x: x[1], reverse=True)
            
            candidate_expansion = [ent for ent, score in sorted_combined_with_scores]
            self.ambiguous_tuple_dict[q_entity] = candidate_expansion

        self.output("候选扩展后：模糊准确度为：\n")
        self.acuracy_test(self.ambiguous_tuple_dict)

        self.output("总准确度：\n")
        self.acuracy_test(self.ambiguous_tuple_dict | self.has_aligned_top10)

        self.not_align_ent = not_aligned_ent1 | not_aligned_ent2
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
        src_o_name_mat = dict_to_matrix(src_ids, self.o_name_emb_dict)
        src_t_name_mat = dict_to_matrix(src_ids, self.t_name_emb_dict)
        src_e_name_mat = dict_to_matrix(src_ids, self.e_name_emb_dict)
        src_desc_mat = dict_to_matrix(src_ids, self.desc_emb_dict)
        src_type_mat = dict_to_matrix(src_ids, self.type_emb_dict)
        src_img_mat = dict_to_matrix(src_ids, self.img_emb_dict)

        # tgt_emb
        tgt_ids = list(not_aligned_ent2)
        tgt_o_name_mat = dict_to_matrix(tgt_ids,self.o_name_emb_dict)
        tgt_t_name_mat = dict_to_matrix(tgt_ids, self.t_name_emb_dict)
        tgt_e_name_mat = dict_to_matrix(tgt_ids, self.e_name_emb_dict)
        tgt_desc_mat = dict_to_matrix(tgt_ids, self.desc_emb_dict)
        tgt_type_mat = dict_to_matrix(tgt_ids, self.type_emb_dict)
        tgt_img_mat = dict_to_matrix(tgt_ids, self.img_emb_dict)
        o_name_sim_mat = np.matmul(src_o_name_mat, tgt_o_name_mat.T)
        t_name_sim_mat = np.matmul(src_t_name_mat, tgt_t_name_mat.T)
        e_name_sim_mat = np.matmul(src_e_name_mat, tgt_e_name_mat.T)
        c_name_sim_mat = np.matmul(src_t_name_mat, tgt_e_name_mat.T) 
        desc_sim_mat = np.matmul(src_desc_mat, tgt_desc_mat.T)
        type_sim_mat = np.matmul(src_type_mat, tgt_type_mat.T)
        img_sim_mat = np.matmul(src_img_mat, tgt_img_mat.T)
        src_id_to_idx = {eid: i for i, eid in enumerate(src_ids)}
        tgt_id_to_idx = {eid: i for i, eid in enumerate(tgt_ids)}
        tgt_idx_to_id = {i: eid for i, eid in enumerate(tgt_ids)}
        for ent, candi_list in self.ambiguous_tuple_dict.items():
            u_idx = src_id_to_idx[ent]
            if len(candi_list) < 20:
                if self.side == 'N':
                    combined_scores = (o_name_sim_mat[u_idx]  + t_name_sim_mat[u_idx] + e_name_sim_mat[u_idx] + desc_sim_mat[u_idx] + type_sim_mat[u_idx] + img_sim_mat[u_idx])
                else:
                    combined_scores = (e_name_sim_mat[u_idx]  + type_sim_mat[u_idx] + desc_sim_mat[u_idx] + img_sim_mat[u_idx])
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
                    't_name': t_name_sim_mat[u_idx, candi_indices],
                    'e_name': e_name_sim_mat[u_idx, candi_indices],
                    'c_name': c_name_sim_mat[u_idx, candi_indices],
                    'desc': desc_sim_mat[u_idx, candi_indices],
                    'type': type_sim_mat[u_idx, candi_indices],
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

    def compute_sim_based_entropy(self, sim_array):
        if sim_array is None or len(sim_array) == 0:
            return 1.0
        temp = 0.06
        scaled_sim = sim_array / temp
        exp_sim = np.exp(scaled_sim - np.max(scaled_sim))
        probs = exp_sim / (exp_sim.sum() + 1e-9)
        
        entropy = -np.sum(probs * np.log2(probs + 1e-9))
        max_entropy = np.log2(len(sim_array)) if len(sim_array) > 1 else 1.0
        return entropy / max_entropy

    def expan_ambiguity_rerank2(self, q_entity, candidates: list, sim_dict: dict):
        import numpy as np
        use_name = (self.side == 'N')
        k = len(candidates)
        M_max = 4 + (3 if use_name else 0) 
        
        modalities = {
            'o_name': np.array(sim_dict['o_name']) if use_name else None,
            't_name': np.array(sim_dict['t_name']) if use_name else None,
            'c_name': np.array(sim_dict['c_name']), 

            'e_name': np.array(sim_dict['e_name']), 
            'desc': np.array(sim_dict['desc']),
            'type': np.array(sim_dict['type']),
            'img': np.array(sim_dict['img'])
        }
        static_weights = {
            'o_name': 1.2, 't_name': 1.5, 'e_name': 1.5, 'c_name': 1.5, 
            'desc': 0.8, 'type': 1, 'img': 0
        }
        
        current_total_sim = np.zeros(k)
        evidences = []
        activated_modalities_per_candidate = np.zeros(k) 
        
        tau_m = 0.5
        def get_evidence(sim):
            return np.exp(np.tanh(sim / tau_m))
        has_expan_name_set = set(self.name_expansion.keys())
        has_orig_name_set = set(self.id_o_Name.keys())
        has_trans_name_set = set(self.id_t_Name.keys())  
        has_desc_set = set(self.desc_expansion.keys())
        has_type_set = set(self.type_expansion.keys())

        for m, sim_array in modalities.items():
            if sim_array is None: continue
            source_has = False
            target_has_mask = np.zeros(k, dtype=bool)

            if m == 'o_name':
                source_has = q_entity in has_orig_name_set
                target_has_mask = np.array([c in has_orig_name_set for c in candidates])
            elif m == 't_name':
                source_has = q_entity in has_trans_name_set
                target_has_mask = np.array([c in has_trans_name_set for c in candidates])
            elif m == 'e_name':
                source_has = str(q_entity) in has_expan_name_set
                target_has_mask = np.array([str(c) in has_expan_name_set for c in candidates])
            elif m == 'c_name':
                source_has = q_entity in has_trans_name_set
                target_has_mask = np.array([str(c) in has_expan_name_set for c in candidates])
            elif m == 'desc':
                source_has = str(q_entity) in has_desc_set
                target_has_mask = np.array([str(c) in has_desc_set for c in candidates])
            elif m == 'type':
                source_has = str(q_entity) in has_type_set
                target_has_mask = np.array([str(c) in has_type_set for c in candidates])
            elif m == 'img':
                source_has = True
                target_has_mask = np.ones(k, dtype=bool)

            if not source_has: continue
            valid_mask = target_has_mask.astype(float)
            current_total_sim += static_weights.get(m, 1.0) * sim_array * valid_mask
            
            ent = self.compute_sim_based_entropy(sim_array)
            quality_weight = 1.0 - ent 
            if quality_weight > 0.1:
                evidences.append(quality_weight * get_evidence(sim_array) * valid_mask)
                activated_modalities_per_candidate += valid_mask
        evidence_sum = np.sum(evidences, axis=0) if evidences else np.zeros(k)
        Q = evidence_sum + activated_modalities_per_candidate + 1.0
        belief = evidence_sum / Q
        uncertainty = (M_max - activated_modalities_per_candidate) / Q
        ambiguity = uncertainty + (1.0 - belief)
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
            return ", ".join(list(set(clean_rels))) 
        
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

    def type_name_desc_expan_with_llm_step2(self):
        self.type_expansion_path = f"Expansion/{self.dataset}/type_expansion.json"
        if os.path.exists(self.type_expansion_path):
            with open(self.type_expansion_path, 'r') as f:
                self.type_expansion = json.load(f)
        else:
            self.type_expansion = {}
        initial_type_expan_count = len(self.type_expansion)
        self.name_expansion_path = f"Expansion/{self.dataset}/name_expansion.json"
        if os.path.exists(self.name_expansion_path):
            with open(self.name_expansion_path, 'r') as f:
                self.name_expansion = json.load(f)
        else:
            self.name_expansion = {}
        initial_name_expan_count = len(self.name_expansion)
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
            MAX_ATTRS = 30
            MAX_RELS = 30

            if str(entity_id) in self.desc_expansion.keys(): # 之前生成过
                continue
            attrs = self.id_Attr.get(entity_id, [])
            rels = self.id_Rel.get(entity_id, [])
            if (len(attrs)==0) and (len(rels)==0):
                continue            

            def process_data_list(data_list, max_count):
                if not data_list:
                    return "None"
                priority_keys = ['label', 'name', 'title', 'abstract', 'description', 'type']
                prioritized = [item for item in data_list if any(key in item.lower() for key in priority_keys)]
                others = [item for item in data_list if item not in prioritized]
                combined = prioritized + others
                truncated = combined[:max_count]
                result_str = ",".join(truncated)
                if len(combined) > max_count:
                    result_str += f",... (and {len(combined) - max_count} more items omitted)"
                return result_str
            clean_attrs = process_data_list(attrs, MAX_ATTRS)
            clean_rels = process_data_list(rels, MAX_RELS)

            origin_name_info = ""
            if self.side == 'N' and entity_id in self.id_o_Name:
                name_val = self.id_o_Name[entity_id]
                if name_val:
                    origin_name_info = f"\n- Original Identity: {name_val}"

            prompt = f"""
                Task: Generate a high-confidence JSON entity profile based on the provided data.
                **IMPORTANT: All fields in the JSON response MUST be in English.**

                [Source Data]
                - Entity ID Info: {origin_name_info}
                - Attributes: 
                {clean_attrs}
                - Relations: 
                {clean_rels}

                [Strict Extraction Rules]
                1. **Name Determination (English Only)**: 
                - The extracted name MUST be in English. If the source data is in another language, translate it to its most common official English name.
                - Extract ONLY if an explicit identifier exists (name/label/title) OR if the logical evidence uniquely identifies a specific entity.
                - If aliases exist, return the format: "Primary Name (Alias)".
                - **CRITICAL**: Set "name": null if the identity is generic, vague, or not 100% certain.

                2. **Type Identification (Open Vocabulary)**: 
                - Analyze the attributes and relations to determine the entity's categories.
                - Provide the types in **English** (e.g., ["Human", "Musician"], ["City", "Capital"], ["Company"]).
                - Return a list of all applicable types, from specific to general.
                - If no specific type can be inferred, provide a single-word general category (e.g., ["Object"], ["Place"]).

                3. **Description**: 
                - Provide a concise, factual summary of the entity in English based strictly on the provided data.

                [Output Constraint]
                - Respond ONLY with a valid JSON object. 
                - Honesty is prioritized: if the entity's specific identity is unclear, "name" must be null.

                [Output Format]
                {{
                    "name": "English Name or null",
                    "type": ["Type1", "Type2"],
                    "description": "Concise summary in English."
                }}
            """
            try:
                response = self.llm.chat.completions.create(
                # model="claude-opus-4-5-20251101", 
                model = "DeepSeek-V3.2",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that outputs JSON."},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_object"}, 
                temperature=0.1 
                )

                usage = response.usage
                prompt_tokens = usage.prompt_tokens        
                completion_tokens = usage.completion_tokens 

                # INPUT_PRICE_PER_M = 25
                # OUTPUT_PRICE_PER_M = 125
                INPUT_PRICE_PER_M = 1.58
                OUTPUT_PRICE_PER_M = 2.37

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

tester = CARE(dataset='zh_en', side='N', top_k=10)
tester.information_expansion(thred=0.2)
tester = CARE(dataset='ja_en', side='N', top_k=10)
tester.information_expansion(thred=0.2)
tester = CARE(dataset='fr_en', side='N', top_k=10)
tester.information_expansion(thred=0.2)