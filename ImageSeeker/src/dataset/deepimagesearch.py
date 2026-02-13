"""
load, iterate, and evaluate on DeepImageSearch benchmark dataset.

File Structure:
    dataset_path
    |- images
        |- {user_id}
            |- {photo_id}.jpg
    |- metadata
        |- {user_id}.jsonl
            - each line is a json object:
                {
                    "photo_id": "",
                    "metadata": {
                        "taken_time": "YY-MM-DD HH:MM:SS",
                        "longitude": ...,  # float. if not available, this key will be missing.
                        "latitude": ...,  # float. if not available, this key will be missing.
                        "accuracy": ...,  # float. if not available, this key will be missing.
                        "address": "",  # string. if not available, this key will be missing.
                        "capturedevice": "",  # string. if not available, this key will be missing.
                    }
                }
    |- queries.jsonl
        - each line is a json object:
            {
                "query_id": "",
                "user_id": "",
                "query": "",
                "answer": ["{photo_id1}", "{photo_id2}", ...],
                "event_type": "inter-event" | "intra-event"
            }
    
    run_id_dir:
    |- eval_samples.jsonl: JSONL file saving per sample evaluation results. each line is:
        {
            "query_id": "", 
            "user_id": "",
            "query": "", 
            "answer": ["{photo_id1}", "{photo_id2}", ...],
            "prediction": ["{photo_id1}", "{photo_id2}", ...],
            "tp": int,
            "fp": int,
            "fn": int,
            "em": int,
            "iou": float,
            "precision": float,
            "recall": float,
            "f1": float
        }
    |- eval_summary.json: JSON file saving overall evaluation results. the data structure is:
        {
            "n_samples": {
                "total": int,
                "inter_event": int,
                "intra_event": int
            },
            "aggregation": {
                "total": {
                    "macro": {
                        "em": float,
                        "iou": float,
                        "precision": float,
                        "recall": float,
                        "f1": float},
                    "micro": {
                        "tp": int,
                        "fp": int,
                        "fn": int,
                        "iou": float,
                        "precision": float,
                        "recall": float,
                        "f1": float}
                    },
                },
                "inter_event": {...},
                "intra_event": {...}
            },
            "set_size": {
                "avg_answer_size": {
                    "total": float,
                    "inter_event": float,
                    "intra_event": float
                },
                "avg_pred_size": {...}
            },
            "notes": {
                "empty_pred_count": {
                    "total": int,
                    "inter_event": int,
                    "intra_event": int
                }
            }
        }

    retriever_dir:
    |- eval_samples.jsonl: JSONL file saving per sample evaluation results. each line is:
        {
            "query_id": "", 
            "user_id": "",
            "query": "", 
            "answer": ["{photo_id1}", "{photo_id2}", ...],
            "prediction": ["{photo_id1}", "{photo_id2}", ...],
            "topk": int,
            "MAP@{k}": float,
            "Recall@{k}": float,
            "NDCG@{k}": float
        }
    |- eval_summary.json: JSON file saving overall evaluation results. the data structure is:
        {
            "n_samples": int,
            "aggregation": {
                "MAP@{k}": float,
                "Recall@{k}": float,
                "NDCG@{k}": float,
            },
            "notes": {
                "incomplete_pred_count": int
            }
        }
"""
import json
import math
import os
from typing import List, Dict, Any, Set, Iterator, Tuple
from collections import defaultdict
from src.utils.io_utils import save_json, save_jsonl


class DeepImageSearchDataset:
    """
    DeepImageSearchDataset: dataset class that can load queries, iterate by query or by user, load user corpus files, and evaluate predictions.
    """
    def __init__(self, dataset_path: str, image_root: str = None, size: int = None, query_ids: List[str] = None):
        """
        Initialize the DeepImageSearch dataset.
        
        Args:
            dataset_path: Path to the dataset directory
            image_root: Root directory for images. If None, defaults to dataset_path/images
            size: Number of queries to load (subset). If None, load all queries.
            query_ids: List of specific query IDs to load. If None, load all queries.
        """
        # arguments
        self.dataset_path = dataset_path
        self.image_root = image_root
        if image_root is None:
            self.image_root = os.path.join(dataset_path, "images")
        self.size = size
        self.query_ids = set(query_ids) if query_ids is not None else None

        # paths
        self.query_file = os.path.join(dataset_path, "queries.jsonl")
        self.corpus_dir = os.path.join(dataset_path, "metadata")

        # load queries
        self.queries = self.load_queries()
        return
    
    def load_queries(self) -> List[Dict[str, Any]]:
        """
        Load and return queries from the query file.
        If query_ids is specified, filter to only those query IDs.
        If size is specified, return only the first 'size' queries.
        """
        # load queries from query file
        queries = []
        with open(self.query_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    query = json.loads(line)
                    # Filter by query_ids if specified
                    if self.query_ids is None or query["query_id"] in self.query_ids:
                        queries.append(query)
        # sort queries by user_id
        queries.sort(key=lambda x: x["user_id"])
        # Take subset if size is specified
        if self.size is not None and self.size > 0:
            queries = queries[:self.size]
        return queries

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        """
        Iterate queries one by one. Remove answer from the query for testing.
        
        Yields:
            Query dictionary containing query_id, user_id, query (answer excluded)
        """
        for query in self.queries:
            query_copy = {k: v for k, v in query.items() if k != "answer"}
            yield query_copy
    
    def __len__(self) -> int:
        """
        Return the number of queries.
        """
        return len(self.queries)

    def load_user_corpus(self, user_id: str) -> Tuple[Dict[str, str], Dict[str, Any]]:
        """
        Load corpus file for a certain user, return id2path and id2metadata.
        
        Args:
            user_id: User ID to load corpus for
            
        Returns:
            Tuple of (id2path, id2metadata) dictionaries
        """
        user_corpus_file = os.path.join(self.corpus_dir, f"{user_id}.jsonl")
        id2path = {}
        id2metadata = {}
        with open(user_corpus_file, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                photo_id = obj['photo_id']
                id2path[photo_id] = os.path.join(self.image_root, user_id, f"{photo_id}.jpg")
                id2metadata[photo_id] = obj["metadata"]
        return id2path, id2metadata

    def compute_metrics(self, prediction: Set[str], answer: Set[str]) -> Dict[str, Any]:
        """
        Compute evaluation metrics for a single sample.
        
        Args:
            prediction: Set of predicted IDs
            answer: Set of ground truth IDs
            
        Returns:
            Dictionary containing tp, fp, fn, em, iou, precision, recall, f1
        """
        tp = len(prediction & answer)  # True positives: items in both sets
        fp = len(prediction - answer)  # False positives: items in prediction but not in answer
        fn = len(answer - prediction)  # False negatives: items in answer but not in prediction
        
        # Exact match: 1 if sets are equal, 0 otherwise
        em = 1 if prediction == answer else 0
        
        # IoU = TP / (TP + FP + FN)
        iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
        
        # Precision = TP / (TP + FP)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        
        # Recall = TP / (TP + FN)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        
        # F1 = 2TP / (2TP + FP + FN)
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        
        return {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "em": em,
            "iou": iou,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }

    def evaluate(
        self,
        predict_results: List[Dict[str, Any]],
        run_id_dir: str,
        verbose: bool = True
        ) -> Dict[str, Any]:
        """
        Args:
            - predict_results: List of predict results. each line is:
                {
                    "query_id": "",
                    "prediction": ["id1", "id2", ...]
                }
            - run_id_dir: Path to save evaluation results. will save eval_samples.jsonl and eval_summary.json in this directory.
            - verbose: If True, print evaluation results to console. Default is True.
        
        metrics:
            - EM = 1[P=G]
            - IoU = \frac{TP}{TP+FP+FN}
            - precision = \frac{TP}{TP+FP}
            - recall = \frac{TP}{TP+FN}
            - f1 = \frac{2TP}{2TP+FP+FN}
            
        Returns:
            Summary dictionary containing overall metrics
        """
        query_id_to_query = {query["query_id"]: query for query in self.queries}
        
        # Initialize metric collectors for all categories
        categories = ["total", "inter-event", "intra-event"]
        metrics_collector = {
            cat: {
                "macro": {"em": [], "iou": [], "precision": [], "recall": [], "f1": []},
                "micro": {"tp": 0, "fp": 0, "fn": 0},
                "stats": {"n_samples": 0, "answer_size": 0, "pred_size": 0, "empty_pred_count": 0}
            }
            for cat in categories
        }
        
        sample_metrics = []
        
        # Process each sample
        for sample in predict_results:
            query_id = sample["query_id"]
            prediction = sample.get("prediction", [])
            
            if query_id not in query_id_to_query:
                raise ValueError(f"Query ID {query_id} not found in queries")
            
            query_info = query_id_to_query[query_id]
            answer = query_info.get("answer", [])
            event_type = query_info.get("event_type", None)
            
            # Convert to sets and compute metrics
            answer_set = set(answer)
            prediction_set = set(prediction)
            metrics = self.compute_metrics(prediction_set, answer_set)
            
            # Determine which categories to update
            categories_to_update = ["total"]
            if event_type in ["inter-event", "intra-event"]:
                categories_to_update.append(event_type)
            
            # Update metrics for all relevant categories
            for cat in categories_to_update:
                collector = metrics_collector[cat]
                collector["macro"]["em"].append(metrics["em"])
                collector["macro"]["iou"].append(metrics["iou"])
                collector["macro"]["precision"].append(metrics["precision"])
                collector["macro"]["recall"].append(metrics["recall"])
                collector["macro"]["f1"].append(metrics["f1"])
                collector["micro"]["tp"] += metrics["tp"]
                collector["micro"]["fp"] += metrics["fp"]
                collector["micro"]["fn"] += metrics["fn"]
                collector["stats"]["n_samples"] += 1
                collector["stats"]["answer_size"] += len(answer_set)
                collector["stats"]["pred_size"] += len(prediction_set)
                if len(prediction_set) == 0:
                    collector["stats"]["empty_pred_count"] += 1
            
            # Store per-sample result
            sample_metrics.append({
                "query_id": query_id,
                "user_id": query_info["user_id"],
                "query": query_info["query"],
                "answer": answer,
                "prediction": prediction,
                **metrics
            })
        
        # Helper function to compute aggregation metrics
        def compute_aggregation(collector):
            n = collector["stats"]["n_samples"]
            if n == 0:
                return {
                    "macro": {"em": 0.0, "iou": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0},
                    "micro": {"tp": 0, "fp": 0, "fn": 0, "iou": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
                }
            
            macro_avg = {k: sum(v) / n for k, v in collector["macro"].items()}
            
            micro = collector["micro"]
            tp, fp, fn = micro["tp"], micro["fp"], micro["fn"]
            denom_iou = tp + fp + fn
            denom_prec = tp + fp
            denom_recall = tp + fn
            denom_f1 = 2 * tp + fp + fn
            
            return {
                "macro": macro_avg,
                "micro": {
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "iou": tp / denom_iou if denom_iou > 0 else 0.0,
                    "precision": tp / denom_prec if denom_prec > 0 else 0.0,
                    "recall": tp / denom_recall if denom_recall > 0 else 0.0,
                    "f1": (2 * tp) / denom_f1 if denom_f1 > 0 else 0.0
                }
            }
        
        # Build summary
        summary = {
            "n_samples": {cat: metrics_collector[cat]["stats"]["n_samples"] for cat in categories},
            "aggregation": {cat: compute_aggregation(metrics_collector[cat]) for cat in categories},
            "set_size": {
                "avg_answer_size": {
                    cat: (metrics_collector[cat]["stats"]["answer_size"] / metrics_collector[cat]["stats"]["n_samples"]
                          if metrics_collector[cat]["stats"]["n_samples"] > 0 else 0.0)
                    for cat in categories
                },
                "avg_pred_size": {
                    cat: (metrics_collector[cat]["stats"]["pred_size"] / metrics_collector[cat]["stats"]["n_samples"]
                          if metrics_collector[cat]["stats"]["n_samples"] > 0 else 0.0)
                    for cat in categories
                }
            },
            "notes": {
                "empty_pred_count": {cat: metrics_collector[cat]["stats"]["empty_pred_count"] for cat in categories}
            }
        }
        
        # Write results to disk
        os.makedirs(run_id_dir, exist_ok=True)
        
        eval_samples_file = os.path.join(run_id_dir, "eval_samples.jsonl")
        save_jsonl(sample_metrics, eval_samples_file)
        
        eval_summary_file = os.path.join(run_id_dir, "eval_summary.json")
        save_json(summary, eval_summary_file)
        
        # print evaluation results if verbose
        if verbose:
            print("=" * 80)
            print("Evaluation Complete")
            print("=" * 80)
            print(f"Total Queries:      {summary['n_samples']['total']}")
            print(f"Eval Samples File:  {eval_samples_file}")
            print(f"Eval Summary File:  {eval_summary_file}")
            print("")
            print("Evaluation Metrics:")
            print(f"  Intra-event:")
            print(f"    Macro EM:       {summary['aggregation']['intra-event']['macro']['em'] * 100:.1f}")
            print(f"    Macro F1:       {summary['aggregation']['intra-event']['macro']['f1'] * 100:.1f}")
            print(f"  Inter-event:")
            print(f"    Macro EM:       {summary['aggregation']['inter-event']['macro']['em'] * 100:.1f}")
            print(f"    Macro F1:       {summary['aggregation']['inter-event']['macro']['f1'] * 100:.1f}")
            print(f"  Total:")
            print(f"    Macro EM:       {summary['aggregation']['total']['macro']['em'] * 100:.1f}")
            print(f"    Macro F1:       {summary['aggregation']['total']['macro']['f1'] * 100:.1f}")
            print("=" * 80)
        
        return summary

    def compute_retriever_metrics(
        self,
        prediction: List[str],
        answer: Set[str],
        k_values: List[int] = [1, 3, 5, 10]
    ) -> Dict[str, Any]:
        """
        Compute retrieval metrics (MAP@k, Recall@k, NDCG@k) for a single sample.
        
        Args:
            prediction: Ordered list of predicted IDs (ranked retrieval results)
            answer: Set of ground truth relevant IDs
            k_values: List of k values to compute metrics at
            
        Returns:
            Dictionary containing topk and all metrics at each k value
        """
        topk = len(prediction)
        answer_set = answer
        
        # Convert prediction to list if needed and create relevance list
        # relevance[i] = 1 if prediction[i] is in answer, 0 otherwise
        relevance = [1 if pred_id in answer_set else 0 for pred_id in prediction]
        
        # Compute metrics for each k
        metrics = {"topk": topk}
        
        for k in k_values:
            # Take top-k predictions
            k_pred = prediction[:k]
            k_relevance = relevance[:k]
            
            # Recall@k: number of relevant items in top-k / total relevant items
            num_relevant_in_topk = sum(k_relevance)
            total_relevant = len(answer_set)
            recall_at_k = num_relevant_in_topk / total_relevant if total_relevant > 0 else 0.0
            metrics[f"Recall@{k}"] = recall_at_k
            
            # MAP@k: Mean Average Precision at k
            if total_relevant == 0:
                map_at_k = 0.0
            else:
                # Precision at each position where a relevant item is found
                precisions = []
                num_relevant_so_far = 0
                for i, rel in enumerate(k_relevance):
                    if rel == 1:
                        num_relevant_so_far += 1
                        precision_at_i = num_relevant_so_far / (i + 1)
                        precisions.append(precision_at_i)
                # Average precision is the mean of precisions at relevant positions
                map_at_k = sum(precisions) / min(total_relevant, k) if min(total_relevant, k) > 0 else 0.0
            metrics[f"MAP@{k}"] = map_at_k
            
            # NDCG@k: Normalized Discounted Cumulative Gain at k
            if total_relevant == 0:
                ndcg_at_k = 0.0
            else:
                # DCG@k: sum of (relevance[i] / log2(i+2)) for i in [0, k-1]
                dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(k_relevance))
                
                # IDCG@k: ideal DCG (all relevant items ranked first)
                # Sort relevance in descending order for ideal case
                ideal_relevance = sorted([1] * min(total_relevant, k) + [0] * max(0, k - total_relevant), reverse=True)
                idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal_relevance))
                
                ndcg_at_k = dcg / idcg if idcg > 0 else 0.0
            metrics[f"NDCG@{k}"] = ndcg_at_k
        
        return metrics

    def evaluate_retriever(
        self,
        predict_results: List[Dict[str, Any]],
        retriever_dir: str,
        k_values: List[int] = [1, 3, 5, 10],
        verbose: bool = True
        ) -> Dict[str, Any]:
        """
        Evaluate retrieval results using MAP@k, Recall@k, and NDCG@k metrics.
        
        Args:
            predict_results: List of predict results. each line is:
                {
                    "query_id": "",
                    "prediction": ["id1", "id2", ...]  # ordered list (ranked retrieval results)
                }
            retriever_dir: Path to save evaluation results. will save eval_samples.jsonl and eval_summary.json in this directory.
            k_values: List of k values to compute metrics at. Default is [1, 3, 5, 10].
            verbose: If True, print evaluation results to console. Default is True.
        
        Returns:
            Summary dictionary containing overall metrics
        """
        # Create a mapping from query_id to query for quick lookup
        query_id_to_query = {query["query_id"]: query for query in self.queries}
        
        n_samples = len(predict_results)
        
        # Per-sample metrics
        sample_metrics = []
        
        # Aggregate metrics (macro averages) - use dictionaries for dynamic k_values
        map_lists = {k: [] for k in k_values}
        recall_lists = {k: [] for k in k_values}
        ndcg_lists = {k: [] for k in k_values}
        
        # Track incomplete predictions (topk < max(k_values))
        max_k = max(k_values) if k_values else 10
        incomplete_pred_count = 0
        
        # Process each sample
        for sample in predict_results:
            query_id = sample["query_id"]
            prediction = sample.get("prediction", [])
            
            # Look up query information from self.queries
            if query_id not in query_id_to_query:
                raise ValueError(f"Query ID {query_id} not found in queries")
            
            query_info = query_id_to_query[query_id]
            user_id = query_info["user_id"]
            query_text = query_info["query"]
            answer = query_info.get("answer", [])
            
            # Convert answer to set
            answer_set = set(answer)
            
            # Track incomplete predictions (topk < max_k)
            topk = len(prediction)
            if topk < max_k:
                incomplete_pred_count += 1
            
            # Compute metrics
            metrics = self.compute_retriever_metrics(prediction, answer_set, k_values)
            
            # Accumulate metrics for aggregation
            for k in k_values:
                map_lists[k].append(metrics[f"MAP@{k}"])
                recall_lists[k].append(metrics[f"Recall@{k}"])
                ndcg_lists[k].append(metrics[f"NDCG@{k}"])
            
            # Create per-sample result
            sample_result = {
                "query_id": query_id,
                "user_id": user_id,
                "query": query_text,
                "answer": answer,
                "prediction": prediction,
                **metrics
            }
            sample_metrics.append(sample_result)
        
        # Compute macro averages
        aggregation = {}
        for k in k_values:
            aggregation[f"MAP@{k}"] = sum(map_lists[k]) / n_samples if n_samples > 0 else 0.0
            aggregation[f"Recall@{k}"] = sum(recall_lists[k]) / n_samples if n_samples > 0 else 0.0
            aggregation[f"NDCG@{k}"] = sum(ndcg_lists[k]) / n_samples if n_samples > 0 else 0.0
        
        # Create summary
        summary = {
            "n_samples": n_samples,
            "aggregation": aggregation,
            "notes": {
                "incomplete_pred_count": incomplete_pred_count
            }
        }
        
        # Define output file paths
        eval_samples_file = os.path.join(retriever_dir, "eval_samples.jsonl")
        eval_summary_file = os.path.join(retriever_dir, "eval_summary.json")
        
        # Write per-sample results
        os.makedirs(retriever_dir, exist_ok=True)
        save_jsonl(sample_metrics, eval_samples_file)
        
        # Write summary
        save_json(summary, eval_summary_file)
        
        # Print evaluation results if verbose
        if verbose:
            print("=" * 80)
            print("Evaluation Complete")
            print("=" * 80)
            print(f"Total Queries:      {n_samples}")
            print(f"Eval Samples File:  {eval_samples_file}")
            print(f"Eval Summary File:  {eval_summary_file}")
            print("")
            print("Evaluation Metrics:")
            for k in k_values:
                print(f"  MAP@{k:<3}          {summary['aggregation'][f'MAP@{k}'] * 100:.1f}")
            for k in k_values:
                print(f"  Recall@{k:<3}       {summary['aggregation'][f'Recall@{k}'] * 100:.1f}")
            for k in k_values:
                print(f"  NDCG@{k:<3}        {summary['aggregation'][f'NDCG@{k}'] * 100:.1f}")
            print("=" * 80)
        
        return summary
