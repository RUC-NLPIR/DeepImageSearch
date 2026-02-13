"""
infer and evaluate the agent on a dataset.

input:
    - dataset_path: Path to the dataset directory

output:
    - output_dir/run_ids.json
    - output_dir/run_id/trace/<query_id>/agent_trace.txt
    - output_dir/run_id/predictions.jsonl
    - output_dir/run_id/eval_samples.jsonl
    - output_dir/run_id/eval_summary.json
    - output_dir/run_id/run.log
"""
import os
import sys
import argparse
import json
import re
import asyncio
import logging
import traceback
from typing import Dict, List, Any, Tuple, Optional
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
from src.utils.io_utils import load_jsonl, setup_logging
from src.utils.arg_utils import add_shared_arguments

# Module-level logger
logger = logging.getLogger(__name__)


def parse_arguments():
    parser = argparse.ArgumentParser()
    
    # Add shared arguments
    parser = add_shared_arguments(parser)
    
    # Add run-specific arguments
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/run",
        help="Output directory"
    )
    
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=20,
        help='Maximum number of concurrent queries to process at once (default: 20)'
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
        "--rerun",
        action="store_true",
        help='If set, do not load existing predictions and rerun all queries.'
    )

    return parser.parse_args()


def extract_answer(state: Dict[str, Any]) -> str:
    """
    content of the last AIMessage.
    """
    messages = state.get("messages", [])
    for msg in reversed(messages):
        if hasattr(msg, "__class__") and msg.__class__.__name__ == "AIMessage":
            return extract_text_content(msg.content)
    return ""


def parse_prediction(answer_str: str) -> List[str]:
    """
    Parse photo IDs from answer string.
    
    Primary pattern: "The final answer is: ["photo_id1", "photo_id2", ...]."
    Also tries various fallback patterns to extract photo IDs.
    """
    if not answer_str:
        return []

    # Isolate the final answer text if the key phrase exists.
    marker_list = ["The final answer is:", "Final Answer", "FINAL ANSWER", "final answer", "ANSWER", "answer", "Answer"]
    for marker in marker_list:
        if marker in answer_str:
            answer_str = answer_str.split(marker)[-1]
            break

    # Look for JSON-style lists: [...]
    bracket_match = re.search(r"\[(.*?)\]", answer_str, re.DOTALL)
    
    if bracket_match:
        content = bracket_match.group(1)
        # 1. Extract items inside brackets.
        # Matches: "123", '123', or 123 (unquoted)
        ids = re.findall(r"['\"](\d+)['\"]|\b(\d+)\b", content)
        parsed_ids = [id_str for group in ids for id_str in group if id_str]
        return [pid.strip() for pid in parsed_ids]

    # 2. Fallback: Look for quoted strings outside of brackets
    # Example: "111", "222"
    quoted_ids = re.findall(r"['\"](\d+)['\"]", answer_str)
    quoted_ids = [pid.strip() for pid in quoted_ids if len(pid) >= 5]
    if quoted_ids:
        return [pid.strip() for pid in quoted_ids]

    # 3. Ultimate Fallback: Extract all continuous numbers
    # Example: 111, 222
    numeric_ids = re.findall(r"\d+", answer_str)
    numeric_ids = [pid for pid in numeric_ids if len(pid) >= 5]
    
    return numeric_ids


async def run_query_with_retry(
    graph,
    state: Dict[str, Any],
    max_retries: int = 8
) -> Dict[str, Any]:
    """
    Execute a query with retry logic for rate limits, timeouts, and 522 server errors.
    
    Args:
        graph: Compiled state graph instance
        state: AlbumState containing all necessary context
        max_retries: Maximum number of retry attempts
    
    Returns:
        Final state after graph execution
    
    Raises:
        Exception: If all retry attempts fail
    """
    for attempt in range(max_retries):
        try:
            return await arun_query(graph, state)
        except Exception as e:
            error_msg = str(e)
            error_type = type(e).__name__
            
            # Check if it's a rate limit error (429) or timeout
            is_rate_limit = (
                "429" in error_msg or
                "rate limit" in error_msg.lower() or
                "RateLimitError" in error_type or
                (hasattr(e, "status_code") and e.status_code == 429) or
                (hasattr(e, "response") and hasattr(e.response, "status_code") and e.response.status_code == 429)
            )
            
            is_timeout = (
                isinstance(e, asyncio.TimeoutError) or
                "timeout" in error_msg.lower() or
                "TimeoutError" in error_type
            )
            
            # Check if it's a 522 ServerError (Cloudflare connection timeout)
            is_server_error_522 = (
                "ServerError" in error_type or
                "522" in error_msg or
                (hasattr(e, "status_code") and e.status_code == 522) or
                (hasattr(e, "response") and hasattr(e.response, "status_code") and e.response.status_code == 522) or
                "Connection timed out" in error_msg or
                "errorcode_522" in error_msg.lower()
            )
            
            # Only retry on rate limits, timeouts, or 522 server errors
            if (is_rate_limit or is_timeout or is_server_error_522) and attempt < max_retries - 1:
                wait_time = 4 ** attempt  # Exponential backoff: 4s, 16s, 64s, 256s, 1024s, 4096s, 16384s, 65536s
                logger.warning(f"  ⚠ Retry attempt {attempt + 1}/{max_retries} after {wait_time}s (error: {error_type})")
                await asyncio.sleep(wait_time)
                continue
            else:
                # Re-raise if not retryable or if we've exhausted retries
                raise


async def process_single_query(
    query_data: Dict[str, Any],
    graph,
    semaphore: asyncio.Semaphore,
    existing_query_ids: set,
    dataset: DeepImageSearchDataset,
    args,
    run_id: str,
    run_id_dir: str,
    predictions_file: str,
    user_corpus_cache: Dict[str, Tuple[Dict[str, str], Dict[str, Any]]],
    write_lock: asyncio.Lock,
    predictions_file_handle,
    pbar: tqdm
) -> Tuple[Optional[Dict[str, Any]], bool]:
    """
    Process a single query asynchronously.
    
    Returns:
        Tuple of (result_dict or None, was_new_prediction)
    """
    query_id = query_data["query_id"]
    query_user_id = query_data["user_id"]
    query_content = query_data["query"]
    
    # Skip if prediction already exists
    if query_id in existing_query_ids:
        pbar.update(1)
        return None, False
    
    # Acquire semaphore for concurrency control
    async with semaphore:
        # Check if we need to switch user (load corpus if not cached)
        if query_user_id not in user_corpus_cache:
            # Load user corpus using dataset method (run in thread pool to avoid blocking)
            id2path, id2metadata = await asyncio.to_thread(
                dataset.load_user_corpus, query_user_id
            )
            user_corpus_cache[query_user_id] = (id2path, id2metadata)
        
        current_id2path, current_id2metadata = user_corpus_cache[query_user_id]
        
        # Convert string query to MultimodalQuery format
        multimodal_query: MultimodalQuery = [{"type": "text", "content": query_content}]
        
        # Create trace directory
        trace_dir = os.path.join(run_id_dir, "traces", query_id)
        
        # Create query state
        state = create_query_state(
            user_id=query_user_id,
            id2path=current_id2path,
            id2metadata=current_id2metadata,
            query=multimodal_query,
            trace_dir=trace_dir,
            assistant_io_verbose=False,
            max_turns=args.max_turns,
            max_context_tokens=args.max_context_tokens
        )
        
        # Run query with retry logic
        try:
            final_state = await run_query_with_retry(graph, state)
            answer_str = extract_answer(final_state)
            prediction = parse_prediction(answer_str)
            
        except Exception as e:
            error_msg = str(e)
            if 'Visit <a href="https://www.cloudflare.com/5xx-error-landing?utm_source=errorcode_500&utm_campaign=api.uniapi.io" target="_blank" rel="noopener noreferrer">cloudflare.com</a> for more information.' in error_msg:
                error_msg = "API returned 500 Internal Server Error (likely Cloudflare/server issue)"
            logger.error(f"  ✗ Error executing query {query_id}: {error_msg}")
            logger.error(f"  Detailed traceback:\n{traceback.format_exc()}")
            prediction = []
        
        # Create prediction result
        result = {
            "query_id": query_id,
            "user_id": query_user_id,
            "query": query_content,
            "prediction": prediction
        }
        
        # Thread-safe file writing
        async with write_lock:
            await asyncio.to_thread(
                predictions_file_handle.write,
                json.dumps(result, ensure_ascii=False) + "\n"
            )
            await asyncio.to_thread(predictions_file_handle.flush)
        
        pbar.update(1)
        return result, True


async def process_predictions(
    dataset: DeepImageSearchDataset,
    graph,
    args,
    run_id: str,
    run_id_dir: str
) -> Tuple[List[Dict[str, Any]], int, set]:
    """
    Load existing predictions and process queries concurrently.
    
    Args:
        dataset: DeepImageSearchDataset instance
        graph: Compiled state graph instance
        args: Command-line arguments
        run_id: Run ID string
        run_id_dir: Directory path for the run
    
    Returns:
        Tuple of (predict_results, new_predictions_count, existing_query_ids)
    """
    # --------------- Load Existing Predictions ---------------
    predictions_file = os.path.join(run_id_dir, "predictions.jsonl")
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
            run_id_dir=run_id_dir,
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
    
    return predict_results, new_predictions_count, existing_query_ids


async def main():
    # Parse CLI arguments
    args = parse_arguments()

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
    log_file = os.path.join(run_id_dir, "run.log")
    setup_logging(log_file)
    
    # Use module logger (already defined at module level)
    logger.info(f"Run ID: {run_id}")
    logger.info(f"Log file: {log_file}")
    logger.info(f"Arguments: {args}")

    # Handle retriever selection and SEARCH_API_URL setup
    search_api_url = setup_search_api_url(args.retriever)
    logger.info(f"✓ Set SEARCH_API_URL to: {search_api_url} (for retriever: {args.retriever})")
    
    # --------------- Build Graph ---------------
    logger.info("Building agent graph...")
    graph = build_graph(
        agent_model=args.agent,
        memory_model=args.memorymanager,
        without=args.without
    )
    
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

    # --------------- Process Predictions ---------------
    predict_results, new_predictions_count, existing_query_ids = await process_predictions(
        dataset=dataset,
        graph=graph,
        args=args,
        run_id=run_id,
        run_id_dir=run_id_dir
    )
    
    # --------------- Evaluate Results ---------------
    logger.info("Evaluating predictions...")
    predictions_file = os.path.join(run_id_dir, "predictions.jsonl")
    summary = dataset.evaluate(
        predict_results=predict_results,
        run_id_dir=run_id_dir,
        verbose=True
    )


if __name__ == "__main__":
    asyncio.run(main())
