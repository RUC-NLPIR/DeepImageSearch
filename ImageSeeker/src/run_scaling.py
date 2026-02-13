"""
Run test-time scaling study for the agent.

input:
    - dataset_path: Path to the dataset directory

output:
    - output_dir/run_ids.json
    - original directory: output_dir/run_id/original/{run_index}/
    - scaled directory: output_dir/run_id/{strategy}/{scale}/

arguments:
    - num: number of total runs 
    - scales: list of numbers of runs to be scaled and evaluated, default as None
    - strategies: list of strategies to use for the scaling study
        - best: choose the answer with best f1
        - mv: majority voting

description:
    - for run_index in range(num): run the dataset, evaluate predictions, and save them under original directory.
    - if scales is None, set it as range(1, num+1)
    - when all runs are done: for each {scale} in {scales}, read the first {scale} predictions, use different strategies to aggregate the predictions, evaluate the results, and save them under scaled directory.
"""
import os
import sys
import argparse
import json
import asyncio
import logging
from typing import Dict, List, Any, Tuple, Optional
from collections import Counter
from tqdm import tqdm
from dotenv import load_dotenv
load_dotenv()

from src.agent.graph import build_graph
from src.agent.utils import extract_text_content
from src.agent.runner import arun_query, create_query_state
from src.agent.utils import MultimodalQuery
from src.agent.tools.image_search_tool import setup_search_api_url
from src.dataset.deepimagesearch import DeepImageSearchDataset
from src.utils.run_id_manager import RunIDManager
from src.utils.io_utils import load_jsonl, save_jsonl, setup_logging
from src.utils.arg_utils import add_shared_arguments
from src.run import process_single_query

# Module-level logger
logger = logging.getLogger(__name__)


def aggregate_majority_voting(predictions_list: List[List[str]]) -> List[str]:
    """
    Majority voting at list-level: find and return the most common complete prediction list.
    
    Args:
        predictions_list: List of predictions (each is a list of photo IDs)
        
    Returns:
        The most common prediction list
    """
    if not predictions_list:
        return []
    
    # Convert each list to a hashable form (sorted tuple) for counting
    # Sort to ensure [A, B] and [B, A] are treated as the same
    list_counts = Counter()
    list_to_original = {}  # Map from tuple back to original list
    
    for pred in predictions_list:
        sorted_tuple = tuple(sorted(pred))
        list_counts[sorted_tuple] += 1
        # Keep the first occurrence as the representative
        if sorted_tuple not in list_to_original:
            list_to_original[sorted_tuple] = pred
    
    # Return the most common list
    most_common_tuple = list_counts.most_common(1)[0][0]
    return list_to_original[most_common_tuple]


def aggregate_best_by_f1(
    predictions_list: List[List[str]],
    answer: List[str],
) -> List[str]:
    """
    Best: select the prediction with the highest per-query F1 score.
    
    Args:
        predictions_list: List of predictions (each is a list of photo IDs)
        answer: Ground-truth answer list for this query
        
    Returns:
        Prediction with highest F1
    """
    if not predictions_list:
        return []
    answer_set = set(answer)
    best_pred = predictions_list[0]
    best_f1 = -1.0

    for pred in predictions_list:
        pred_set = set(pred)
        tp = len(pred_set & answer_set)
        fp = len(pred_set - answer_set)
        fn = len(answer_set - pred_set)
        denom_f1 = 2 * tp + fp + fn
        f1 = (2 * tp) / denom_f1 if denom_f1 > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_pred = pred

    return best_pred


def aggregate_predictions(
    predictions_list: List[List[str]],
    strategy: str,
    answer: Optional[List[str]] = None
) -> List[str]:
    """
    Aggregate multiple predictions using the specified strategy.
    
    Args:
        predictions_list: List of predictions (each is a list of photo IDs)
        strategy: Aggregation strategy ('mv', 'best')
        answer: Ground-truth answer list (required for 'best')
        
    Returns:
        Aggregated prediction (list of photo IDs)
    """
    if strategy == "mv":
        return aggregate_majority_voting(predictions_list)
    if strategy == "best":
        if answer is None:
            raise ValueError("answer must be provided when strategy='best'")
        return aggregate_best_by_f1(predictions_list, answer)
    raise ValueError(f"Unknown strategy: {strategy}. Must be one of ['mv', 'best']")


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Run test-time scaling study for the agent")
    
    # Add shared arguments
    parser = add_shared_arguments(parser)
    
    # Add scaling-specific arguments
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/run_scaling",
        help="Output directory"
    )
    
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=20,
        help="Maximum number of concurrent queries to process at once"
    )
    
    parser.add_argument(
        "--size",
        type=int,
        default=None,
        help="Number of queries to process (subset of dataset). If None, process all queries."
    )
    
    parser.add_argument(
        "--query-ids",
        nargs="*",
        type=str,
        default=None,
        help="List of specific query IDs to process. If not specified, process all queries."
    )

    parser.add_argument(
        "--rerun",
        action="store_true",
        help='If set, do not load existing predictions and rerun all queries.'
    )

    parser.add_argument(
        "--num",
        type=int,
        default=8,
        help="Number of total runs to execute"
    )
    
    parser.add_argument(
        "--scales",
        nargs="*",
        type=int,
        default=None,
        help="List of numbers of runs to be scaled and evaluated. If None, defaults to range(1, num+1)"
    )
    
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=["best", "mv"],
        default=["best", "mv"],
        help="List of strategies to use for the scaling study"
    )
    
    return parser.parse_args()


async def run_single_iteration(
    run_index: int,
    dataset: DeepImageSearchDataset,
    graph,
    args,
    run_id: str,
    run_id_dir: str,
    logger
) -> List[Dict[str, Any]]:
    """
    Run a single iteration of the dataset and evaluate predictions.
    
    Args:
        run_index: Index of the current run
        dataset: DeepImageSearchDataset instance
        graph: Compiled state graph instance
        args: Command-line arguments
        run_id: Run ID string
        run_id_dir: Directory path for the run
        logger: Logger instance
        
    Returns:
        Prediction records for this run
    """
    # Create subdirectory for this run
    iteration_dir = os.path.join(run_id_dir, "original", str(run_index+1))
    os.makedirs(iteration_dir, exist_ok=True)
    
    logger.info(f"=== Run {run_index + 1}/{args.num} ===")
    logger.info(f"Output directory: {iteration_dir}")
    
    # --------------- Load Existing Predictions ---------------
    predictions_file = os.path.join(iteration_dir, "predictions.jsonl")
    if args.rerun or not os.path.exists(predictions_file):
        existing_predictions = []
        existing_query_ids = set()
    else:
        existing_predictions = load_jsonl(predictions_file)  
        existing_query_ids = set(prediction["query_id"] for prediction in existing_predictions)
    logger.info(f"✓ Loaded {len(existing_predictions)} existing predictions")
    
    # --------------- Process Queries Concurrently ---------------
    predict_results = existing_predictions
    new_predictions_count = 0
    
    # Open file in append mode to save predictions incrementally (or write mode if rerun)
    file_mode = "w" if args.rerun else "a"
    predictions_file_handle = open(predictions_file, file_mode, encoding="utf-8")
    
    # Create semaphore for concurrency control
    semaphore = asyncio.Semaphore(args.max_concurrent)
    write_lock = asyncio.Lock()
    
    # Cache for user corpus data (to avoid reloading for same user)
    user_corpus_cache: Dict[str, Tuple[Dict[str, str], Dict[str, Any]]] = {}
    
    # Process all queries concurrently
    tasks = []
    pbar = tqdm(total=len(dataset), desc="Processing queries")
    for query_data in dataset:
        task = process_single_query(
            query_data=query_data,
            graph=graph,
            semaphore=semaphore,
            existing_query_ids=existing_query_ids,
            dataset=dataset,
            args=args,
            run_id=run_id,
            run_id_dir=iteration_dir,
            predictions_file=predictions_file,
            user_corpus_cache=user_corpus_cache,
            write_lock=write_lock,
            predictions_file_handle=predictions_file_handle,
            pbar=pbar
        )
        tasks.append(task)
    
    # Wait for all tasks to complete
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Process results
    for task_result in results:
        if isinstance(task_result, Exception):
            # Handle exceptions from gather
            logger.error(f"  ✗ Unexpected error: {task_result}")
            continue
        if isinstance(task_result, tuple):
            result, was_new = task_result
            if result is not None and was_new:
                predict_results.append(result)
                new_predictions_count += 1
    
    # Close the predictions file
    predictions_file_handle.close()
    pbar.close()
    
    if new_predictions_count > 0:
        logger.info(f"✓ Saved {new_predictions_count} new predictions")
    else:
        logger.info(f"✓ All queries already have predictions, skipped processing")
    
    logger.info(f"✓ Total predictions: {len(predict_results)}")
    
    # Evaluate results
    logger.info("Evaluating predictions...")
    summary = dataset.evaluate(
        predict_results=predict_results,
        run_id_dir=iteration_dir,
        verbose=True
    )
    logger.info(f"✓ Evaluation complete")
    
    return predict_results


async def aggregate_and_evaluate(
    scale: int,
    strategy: str,
    all_predictions: List[List[Dict[str, Any]]],
    dataset: DeepImageSearchDataset,
    run_id_dir: str,
    logger
) -> Dict[str, Any]:
    """
    Aggregate predictions from multiple runs using the specified strategy and evaluate.
    
    Args:
        scale: Number of runs to use for aggregation
        strategy: Aggregation strategy
        all_predictions: List of predictions from all runs
        dataset: Dataset instance
        run_id_dir: Directory path for the run
        logger: Logger instance
        
    Returns:
        Evaluation summary
    """
    # Create subdirectory for this strategy and scale
    strategy_dir = os.path.join(run_id_dir, strategy, str(scale))
    os.makedirs(strategy_dir, exist_ok=True)
    
    logger.info(f"  Aggregating with {strategy} (scale={scale})")
    
    # Get the first {scale} runs
    runs_to_use = all_predictions[:scale]
    
    # Group predictions by query_id
    query_id_to_query = {query["query_id"]: query for query in dataset.queries}
    query_predictions: Dict[str, Dict[str, Any]] = {}
    
    for run_predictions in runs_to_use:
        for pred in run_predictions:
            query_id = pred["query_id"]
            if query_id not in query_predictions:
                query_predictions[query_id] = {
                    "query_id": query_id,
                    "user_id": pred["user_id"],
                    "query": pred["query"],
                    "answer": query_id_to_query[query_id]["answer"],
                    "predictions_list": []
                }
            query_predictions[query_id]["predictions_list"].append(pred["prediction"])
    
    # Aggregate predictions for each query
    aggregated_results = []
    for query_id, query_data in query_predictions.items():
        aggregated_pred = aggregate_predictions(
            predictions_list=query_data["predictions_list"],
            strategy=strategy,
            answer=query_data["answer"]
        )
        
        aggregated_results.append({
            "query_id": query_id,
            "user_id": query_data["user_id"],
            "query": query_data["query"],
            "prediction": aggregated_pred
        })
    
    # Save aggregated predictions
    predictions_file = os.path.join(strategy_dir, "predictions.jsonl")
    save_jsonl(aggregated_results, predictions_file)
    
    # Evaluate aggregated predictions
    summary = dataset.evaluate(
        predict_results=aggregated_results,
        run_id_dir=strategy_dir,
        verbose=True
    )
    
    logger.info(f"    ✓ {strategy} (scale={scale}): Complete")
    
    return summary


async def main():
    """Main function for scaling study."""
    # Parse arguments
    args = parse_arguments()
    
    # Set scales if not provided
    if args.scales is None:
        args.scales = list(range(1, args.num + 1))
    
    # --------------- Generate Run ID ---------------
    run_id_manager = RunIDManager(args.output_dir)
    config = {
        "agent": args.agent,
        "memorymanager": args.memorymanager,
        "retriever": args.retriever,
        "max_turns": args.max_turns,
        "max_context_tokens": args.max_context_tokens
    }
    if args.without:
        config["without"] = sorted(args.without)  # Sort for consistent run IDs
    run_id = run_id_manager.generate_run_id(config)

    run_id_dir = os.path.join(args.output_dir, run_id)
    os.makedirs(run_id_dir, exist_ok=True)
    
    # --------------- Setup Logging ---------------
    log_file = os.path.join(run_id_dir, "scaling.log")
    setup_logging(log_file)
    
    logger.info(f"Run ID: {run_id}")
    logger.info(f"Log file: {log_file}")
    logger.info(f"Number of runs: {args.num}")
    logger.info(f"Scales to evaluate: {args.scales}")
    logger.info(f"Strategies: {args.strategies}")
    logger.info(f"Arguments: {args}")
    
    # Handle retriever selection and SEARCH_API_URL setup
    search_api_url = setup_search_api_url(args.retriever)
    logger.info(f"✓ Set SEARCH_API_URL to: {search_api_url} (for retriever: {args.retriever})")
    
    # --------------- Build Graph ---------------
    logger.info("Building agent graph...")
    graph = build_graph(
        agent_model=args.agent,
        memory_model=args.memorymanager,
        without=args.without,
    )
    logger.info("✓ Graph built successfully")
    
    # --------------- Load Dataset ---------------
    logger.info(f"Loading dataset from: {args.dataset_path}")
    if args.query_ids:
        logger.info(f"Filtering to {len(args.query_ids)} specific query IDs")
    dataset = DeepImageSearchDataset(
        dataset_path=args.dataset_path,
        size=args.size,
        query_ids=args.query_ids
    )
    logger.info(f"✓ Loaded {len(dataset)} queries")
    
    # --------------- Run Multiple Iterations ---------------
    logger.info("")
    logger.info("=" * 80)
    logger.info("PHASE 1: Running original iterations")
    logger.info("=" * 80)
    
    all_predictions = []
    
    for run_index in range(args.num):
        predictions = await run_single_iteration(
            run_index=run_index,
            dataset=dataset,
            graph=graph,
            args=args,
            run_id=run_id,
            run_id_dir=run_id_dir,
            logger=logger
        )
        all_predictions.append(predictions)
        logger.info("")
    
    logger.info("✓ All original runs completed")
    
    # --------------- Aggregate and Evaluate ---------------
    logger.info("")
    logger.info("=" * 80)
    logger.info("PHASE 2: Aggregating and evaluating at different scales")
    logger.info("=" * 80)
    
    for scale in args.scales:
        logger.info(f"\nEvaluating scale: {scale}")
        for strategy in args.strategies:
            await aggregate_and_evaluate(
                scale=scale,
                strategy=strategy,
                all_predictions=all_predictions,
                dataset=dataset,
                run_id_dir=run_id_dir,
                logger=logger
            )
    return


if __name__ == "__main__":
    asyncio.run(main())

