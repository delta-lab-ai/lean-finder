
import argparse
import json
import os
import random
import glob
import pickle
from tqdm import tqdm
import subprocess
import numpy as np


def search(args):
    print('Searching corpus embedding within query embedding')
    # Step 3: search corpus embedding within query embedding
    index_files = glob.glob(os.path.join(args.query_emb_dir, 'query.*.pkl'))
    reps_list, lookup_list = [], []
    for path in index_files:
        with open(path, 'rb') as f:
            reps, lookup = pickle.load(f)
            print(reps.shape, type(lookup))
            reps_list.append(reps)
            lookup_list += lookup
    reps_array = np.vstack(reps_list)
    print(reps_array.shape)
    with open(os.path.join(args.query_emb_dir, 'query.pkl'), 'wb') as f:
        pickle.dump((reps_array, lookup_list), f)
    command = [
        'set', '-f', '&&', 'python', '-m', 'tevatron.retriever.driver.search',
        '--query_reps', os.path.join(args.query_emb_dir, 'query.pkl'),
        '--passage_reps', os.path.join(args.corpus_emb_dir, 'corpus.*.pkl'), 
        '--depth', str(args.top_k),
        '--batch_size', str(args.batch_size),
        '--save_text',
        '--save_ranking_to', os.path.join(args.save_dir, 'retrieval.txt'),
    ]
    subprocess.run(command[3:])

def evaluate(args):
    print('Evaluating retrieval results')

    print("First, Loading retrieval results")
    retrieval_results = {}
    with open(os.path.join(args.save_dir, 'retrieval.txt'), 'r', encoding='utf-8') as f:
        content = f.read().strip()
        for line in tqdm(content.split(sep='\n')):
            parts = line.split(sep='\t')
            query_id, docid = int(parts[0]), int(parts[1])
            if query_id not in retrieval_results:
                retrieval_results[query_id] = [docid]
            else:
                retrieval_results[query_id].append(docid)

    print("Second, Loading ground truth data")
    ground_truth = {}
    with open(args.eval_file, 'r', encoding='utf-8') as f:
        for line in tqdm(f):
            data = json.loads(line.strip())
            # Extract query_id and positive labels (all_ids)
            query_id = data.get('query_id')  # Handle different possible key names
            positive_ids = data['all_ids']
            ground_truth[query_id] = positive_ids
    
    print("Third, Calculating metrics")
    recall_1_list = []
    recall_5_list = []
    recall_10_list = []
    mrr_list = []
    
    matched_queries = 0
    total_queries = len(ground_truth)
    
    for query_id, positive_ids in tqdm(ground_truth.items()):
        if int(query_id) not in retrieval_results:
            raise ValueError(f"No retrieval results for query {query_id}")
        
        matched_queries += 1
        retrieved_docs = retrieval_results[int(query_id)]
        positive_set = set(positive_ids)
        
        # Calculate recall@1
        correct_at_1 = 1 if len(retrieved_docs) > 0 and retrieved_docs[0] in positive_set else 0
        recall_1 = correct_at_1 / len(positive_ids)
        recall_1_list.append(recall_1)
        
        # Calculate recall@5
        correct_at_5 = len(positive_set.intersection(retrieved_docs[:5]))
        recall_5 = correct_at_5 / len(positive_ids)
        recall_5_list.append(recall_5)
        
        # Calculate recall@10
        correct_at_10 = len(positive_set.intersection(retrieved_docs[:10]))
        recall_10 = correct_at_10 / len(positive_ids)
        recall_10_list.append(recall_10)
        
        # Calculate MRR
        mrr_score = 0.0
        for j, doc_id in enumerate(retrieved_docs):
            if doc_id in positive_set:
                mrr_score = 1.0 / (j + 1)
                break
        mrr_list.append(mrr_score)
    
    # Calculate final metrics
    final_recall_1 = 100 * np.mean(recall_1_list)
    final_recall_5 = 100 * np.mean(recall_5_list)
    final_recall_10 = 100 * np.mean(recall_10_list)
    final_mrr = np.mean(mrr_list)
    
    print(f"\n=== Evaluation Results ===")
    print(f"Total queries in ground truth: {total_queries}")
    print(f"Queries with retrieval results: {matched_queries}")
    print(f"Recall@1: {final_recall_1:.4f}%")
    print(f"Recall@5: {final_recall_5:.4f}%")
    print(f"Recall@10: {final_recall_10:.4f}%")
    print(f"MRR: {final_mrr:.4f}")
    
    # Save results to file
    results = {
        'total_queries': total_queries,
        'matched_queries': matched_queries,
        'recall_1': final_recall_1,
        'recall_5': final_recall_5,
        'recall_10': final_recall_10,
        'mrr': final_mrr
    }
    
    results_file = os.path.join(args.save_dir, 'evaluation_results.json')
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"Results saved to: {results_file}")
    
    return results


if __name__ == "__main__":
    # build parser
    parser = argparse.ArgumentParser()
    parser.add_argument('--top_k', type=int, default=500)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--save_dir', type=str)
    parser.add_argument('--query_emb_dir', type=str)
    parser.add_argument('--corpus_emb_dir', type=str)
    parser.add_argument('--eval_file', type=str)
    args = parser.parse_args()
    
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)
    search(args)
    evaluate(args)
    # Step 4: build training data
    #build_training_data(args)