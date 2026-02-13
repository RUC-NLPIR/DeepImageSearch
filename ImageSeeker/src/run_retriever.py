"""
Evaluate retriever models on the dataset.

input:
    - dataset-path
    - retriever
    - output-dir: output/run_retriever/

output:
    - output/run_retriever/{retriever}/predictions.jsonl: add "prediction" field to each line, the value is the top 10 predictions.
    - output/run_retriever/{retriever}/eval_samples.jsonl: evaluation samples.
    - output/run_retriever/{retriever}/eval_summary.json: evaluation summary.
"""
import os
import argparse
import json
import requests
import time
from typing import Dict, List, Any, Tuple
from tqdm import tqdm
from dotenv import load_dotenv
load_dotenv()

from src.dataset.deepimagesearch import DeepImageSearchDataset
from src.utils.io_utils import load_jsonl, save_jsonl


def parse_arguments():
    parser = argparse.ArgumentParser()
    
    parser.add_argument(
        "--dataset-path",
        type=str,
        required=True,
        default="DeepImageSearch",
        help="Path to the dataset"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/run_retriever",
        help="Output directory"
    )
    
    parser.add_argument(
        "--retriever",
        type=str,
        required=True,
        choices=["Qwen/Qwen3-VL-Embedding-2B", "Qwen/Qwen3-VL-Embedding-8B", "ByteDance/Seed-1.6-Embedding"],
        help='Retriever model to use. Will read SEARCH_API_URL_MAP from .env and set SEARCH_API_URL accordingly.'
    )
    
    parser.add_argument(
        "--size",
        type=int,
        default=None,
        help='Number of queries to process (subset of dataset). If None, process all queries.'
    )
    
    parser.add_argument(
        "--query-ids",
        nargs="*",
        type=str,
        default=None,
        help='List of specific query IDs to process. If not specified, process all queries.'
    )
    
    parser.add_argument(
        "--k-values",
        nargs="+",
        type=int,
        default=[1, 3, 5, 10],
        help='List of k values to compute metrics at. Default is [1, 3, 5, 10].'
    )
    
    return parser.parse_args()


def perform_multimodal_search(
    search_api_url: str,
    user_id: str,
    query: List[Dict[str, Any]],
    top_k: int = 10,
    subset_photo_ids: List[str] = None
) -> List[Tuple[str, float]]:
    """
    Perform multimodal search using the search API.
    
    Args:
        search_api_url: URL of the search API endpoint
        user_id: User ID
        query: Query in format [{"type": "text", "content": "..."}]
        top_k: Number of top results to return
        subset_photo_ids: Optional list of photo IDs to restrict search within
    
    Returns:
        List of (photo_id, score) tuples
    """
    query_request = {
        "user_id": user_id,
        "query": query,
        "top_k": top_k,
        "subset_photo_ids": subset_photo_ids
    }
    
    try:
        # send request
        start_time = time.time()
        response = requests.post(search_api_url, json=query_request, timeout=30)
        end_time = time.time()
        
        # process response
        results: List[Tuple[str, float]] = []
        if response.status_code == 200:
            # request succeeded
            response_data = response.json()
            if response_data.get("results"):
                # extract photo IDs and scores
                results = [(r["id"], r["score"]) for r in response_data["results"]]
            else:
                print("Failed to get valid results from response.")
                
        else:
            # request failed
            print("Request Error!")
            try:
                error_details = response.json()
                print("Error details: \n", json.dumps(error_details, indent=2, ensure_ascii=False))
            except json.JSONDecodeError:
                print("Unable to parse response: \n", response.text)

    except requests.exceptions.RequestException as e:
        print(f"\nError during requesting: {e}")
        return []
    
    return results


def process_single_query(
    query_data: Dict[str, Any],
    dataset: DeepImageSearchDataset,
    search_api_url: str,
    user_corpus_cache: Dict[str, Tuple[Dict[str, str], Dict[str, Any]]]
) -> Dict[str, Any]:
    """
    Process a single query and return prediction.
    
    Args:
        query_data: Query dictionary with query_id, user_id, query
        dataset: Dataset instance
        search_api_url: URL of the search API endpoint
        user_corpus_cache: Cache for user corpus data
    
    Returns:
        Dictionary with query_id, user_id, query, and prediction (list of top 10 photo IDs)
    """
    query_id = query_data["query_id"]
    query_user_id = query_data["user_id"]
    query_content = query_data["query"]
    
    # Load user corpus if not cached
    if query_user_id not in user_corpus_cache:
        id2path, id2metadata = dataset.load_user_corpus(query_user_id)
        user_corpus_cache[query_user_id] = (id2path, id2metadata)
    
    # Prepare query request
    query_path = [{"type": "text", "content": query_content}]
    
    # Perform search
    search_results = perform_multimodal_search(
        search_api_url=search_api_url,
        user_id=query_user_id,
        query=query_path,
        top_k=10,
        subset_photo_ids=None
    )
    
    # Extract photo IDs (top 10)
    prediction = [photo_id for photo_id, _ in search_results]
    
    # Create result
    result = {
        "query_id": query_id,
        "user_id": query_user_id,
        "query": query_content,
        "prediction": prediction
    }
    
    return result


def main():
    # Parse CLI arguments
    args = parse_arguments()
    
    # Handle retriever selection and SEARCH_API_URL setup
    search_api_url_map_str = os.getenv("SEARCH_API_URL_MAP")
    search_api_url_map = json.loads(search_api_url_map_str)
    search_api_url = search_api_url_map[args.retriever]
    print(f"✓ Set SEARCH_API_URL to: {search_api_url} (for retriever: {args.retriever})")
    
    # Create output directory
    retriever_dir = os.path.join(args.output_dir, args.retriever.replace("/", "_"))
    os.makedirs(retriever_dir, exist_ok=True)
    
    # Load dataset
    print(f"Loading dataset from {args.dataset_path}...")
    dataset = DeepImageSearchDataset(
        dataset_path=args.dataset_path,
        size=args.size,
        query_ids=args.query_ids
    )
    print(f"✓ Loaded {len(dataset)} queries")
    
    # Process queries
    predictions_file = os.path.join(retriever_dir, "predictions.jsonl")
    predict_results = []
    user_corpus_cache: Dict[str, Tuple[Dict[str, str], Dict[str, Any]]] = {}
    
    pbar = tqdm(total=len(dataset), desc="Processing queries")
    
    for query_data in dataset:
        query_id = query_data["query_id"]
        
        try:
            result = process_single_query(
                query_data=query_data,
                dataset=dataset,
                search_api_url=search_api_url,
                user_corpus_cache=user_corpus_cache
            )
            predict_results.append(result)
        except Exception as e:
            print(f"  ✗ Error processing query {query_id}: {e}")
            # Add empty prediction on error
            result = {
                "query_id": query_id,
                "user_id": query_data["user_id"],
                "query": query_data["query"],
                "prediction": []
            }
            predict_results.append(result)
        
        pbar.update(1)
    
    pbar.close()
    
    # Save predictions
    save_jsonl(predict_results, predictions_file)
    print(f"✓ Saved {len(predict_results)} predictions")
    print()
    
    # Evaluate results
    print("Evaluating predictions...")
    summary = dataset.evaluate_retriever(
        predict_results=predict_results,
        retriever_dir=retriever_dir,
        k_values=args.k_values,
        verbose=True
    )
    print("✓ Evaluation complete")

    return

if __name__ == "__main__":
    main()
