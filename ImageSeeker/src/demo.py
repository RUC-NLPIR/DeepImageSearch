import os
import sys
import argparse
import json
import datetime
import asyncio
import logging
from dotenv import load_dotenv
load_dotenv()

from src.agent.graph import build_graph
from src.agent.runner import create_query_state, arun_query
from src.agent.tools.image_search_tool import setup_search_api_url
from src.dataset.deepimagesearch import DeepImageSearchDataset
from src.utils.arg_utils import add_shared_arguments
from src.utils.io_utils import setup_logging

# Module-level logger
logger = logging.getLogger(__name__)


def parse_arguments():
    parser = argparse.ArgumentParser()
    
    # Add shared arguments
    parser = add_shared_arguments(parser)
    
    # Add demo-specific arguments
    parser.add_argument(
        "--output-dir",
        type=str,
        default="output/demo",
        help="Output directory"
    )

    parser.add_argument(
        "--assistant-io-verbose",
        action="store_true",
        help="Enable verbose assistant I/O logging"
    )
    
    parser.add_argument(
        "--message-verbose",
        action="store_false",
        default=True,
        help="Enable verbose message logging (default: True)"
    )

    parser.add_argument(
        "--user-id",
        type=str,
        required=True,
        help="User ID for corpus selection"
    )
    
    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="Query text to search for"
    )

    return parser.parse_args()


async def main():
    # Parse CLI arguments
    args = parse_arguments()

    # Handle retriever selection and SEARCH_API_URL setup
    search_api_url = setup_search_api_url(args.retriever)

    # --------------- Generate Run ID ---------------
    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id_dir = os.path.join(args.output_dir, run_id)
    os.makedirs(run_id_dir, exist_ok=True)

    # --------------- Setup Logging ---------------
    log_file = os.path.join(run_id_dir, "demo.log")
    setup_logging(log_file)
    
    logger.info(f"Run ID: {run_id}")
    
    # --------------- Build Graph ---------------
    graph = build_graph(
        agent_model=args.agent,
        memory_model=args.memorymanager,
        without=args.without
    )
    
    # --------------- Load Dataset ---------------
    logger.info(f"Loading dataset from: {args.dataset_path}")
    dataset = DeepImageSearchDataset(dataset_path=args.dataset_path)
    id2path, id2metadata = dataset.load_user_corpus(args.user_id)
    query = [
        {
            "type": "text",
            "content": args.query
        }
    ]

    # --------------- Run Agent ---------------
    logger.info("Running query...")
    state = create_query_state(
        user_id=args.user_id,
        id2path=id2path,
        id2metadata=id2metadata,
        query=query,
        trace_dir=run_id_dir,
        assistant_io_verbose=args.assistant_io_verbose,
        message_verbose=args.message_verbose,
        max_turns=args.max_turns,
        max_context_tokens=args.max_context_tokens
    )
    
    final_state = await arun_query(graph, state)

    return
    

if __name__ == "__main__":
    asyncio.run(main())
