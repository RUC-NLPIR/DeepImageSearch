import logging
import os
import pickle
import sys
import multiprocessing as mp
import tempfile
import shutil
from contextlib import nullcontext
from typing import List

import numpy as np
from tqdm import tqdm

import torch
import faiss

from torch.utils.data import DataLoader, Subset
from transformers import AutoProcessor
from transformers import (
    HfArgumentParser,
)

from src.arguments import ModelArguments, DataArguments, \
    TevatronTrainingArguments as TrainingArguments
from src.dataset import EncodeDataset
from src.collator import MultiModalEncodeCollator
from src.modeling import EncoderOutput, ImageTextToTextDenseModel, MllamaDenseModel, MultiModalDenseModel

logger = logging.getLogger(__name__)


def get_available_gpus():
    """Get list of available GPUs"""
    if not torch.cuda.is_available():
        return []
    
    # Check CUDA_VISIBLE_DEVICES environment variable
    visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible_devices:
        try:
            return [int(x.strip()) for x in visible_devices.split(',') if x.strip()]
        except ValueError:
            logger.warning(f"Invalid CUDA_VISIBLE_DEVICES: {visible_devices}")
    
    # If not set, return all available GPUs
    return list(range(torch.cuda.device_count()))


def encode_worker(process_id: int, 
                 model_args: ModelArguments,
                 data_args: DataArguments, 
                 training_args: TrainingArguments,
                 temp_dir: str,
                 gpu_id: int = 0) -> str:
    """Encoding worker function for a single process"""
    # Set device
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    training_args.device = device
    
    # Setup logging
    logging.basicConfig(
        format=f"[Process {process_id}] %(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    
    logger.info(f"Starting encoding process {process_id} on device {device}")
    
    # Load processor
    processor = AutoProcessor.from_pretrained(
        model_args.tokenizer_name if model_args.tokenizer_name else model_args.model_name_or_path,
        cache_dir=model_args.cache_dir,
        trust_remote_code=True,
    )
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    processor.tokenizer.padding_side = "left"

    # Set chat template
    if model_args.chat_template is not None:
        processor.tokenizer.chat_template = model_args.chat_template
        processor.chat_template = model_args.chat_template
    elif "mme5" in model_args.model_name_or_path.lower() or "mllama" in model_args.model_name_or_path.lower():
        # Set default chat template for MME5/mllama models
        # Check tokenizer.chat_template because apply_chat_template uses it
        if not hasattr(processor.tokenizer, 'chat_template') or processor.tokenizer.chat_template is None:
            default_chat_template = "{{- bos_token -}}{%- for message in messages -%}    {%- if message['content'] is string -%}        {{- message['content'] -}}    {%- elif message['content'] is iterable -%}        {%- for content in message['content'] -%}            {%- if content['type'] == 'text' -%}                {{- content['text'] -}}            {%- elif content['type'] == 'image' -%}                {{- '<|image|>' -}}            {%- endif -%}        {%- endfor -%}    {%- endif -%}{%- endfor -%}"
            processor.tokenizer.chat_template = default_chat_template
            processor.chat_template = default_chat_template
            logger.info("Set default chat template for MME5/mllama model")

    # Set data type
    if training_args.bf16:
        torch_dtype = torch.bfloat16
    elif training_args.fp16:
        torch_dtype = torch.float16
    else:
        torch_dtype = torch.float32
    
    # Load model
    if "mme5" in model_args.model_name_or_path.lower():
        model = MllamaDenseModel.load(
            model_args.model_name_or_path,
            pooling=model_args.pooling,
            normalize=model_args.normalize,
            lora_name_or_path=model_args.lora_name_or_path,
            cache_dir=model_args.cache_dir,
            dtype=torch_dtype,
            attn_implementation=model_args.attn_implementation
        )
    else:
        model = ImageTextToTextDenseModel.load(
            model_args.model_name_or_path,
            pooling=model_args.pooling,
            normalize=model_args.normalize,
            lora_name_or_path=model_args.lora_name_or_path,
            cache_dir=model_args.cache_dir,
            dtype=torch_dtype,
            attn_implementation=model_args.attn_implementation
        )

    # Create dataset
    encode_dataset = EncodeDataset(data_args=data_args)
    
    # Calculate data range for current process
    total_samples = len(encode_dataset)
    samples_per_process = total_samples // data_args.num_encoding_processes
    start_idx = process_id * samples_per_process
    end_idx = start_idx + samples_per_process if process_id < data_args.num_encoding_processes - 1 else total_samples
    
    logger.info(f"Process {process_id} processing samples {start_idx} to {end_idx-1} (total: {end_idx-start_idx})")
    
    # Create subset dataset
    subset_indices = list(range(start_idx, end_idx))
    subset_dataset = Subset(encode_dataset, subset_indices)
    
    # Create data loader
    encode_collator = MultiModalEncodeCollator(
        data_args=data_args,
        processor=processor,
    )

    encode_loader = DataLoader(
        subset_dataset,
        batch_size=training_args.per_device_eval_batch_size,
        collate_fn=encode_collator,
        shuffle=False,
        drop_last=False,
        num_workers=training_args.dataloader_num_workers,
    )
    
    # Encode
    encoded = []
    lookup_indices = []
    model = model.to(device)
    model.eval()

    for (batch_ids, batch) in tqdm(encode_loader, desc=f"Process {process_id}"):
        lookup_indices.extend(batch_ids)
        with torch.amp.autocast('cuda', dtype=torch_dtype) if training_args.fp16 or training_args.bf16 else nullcontext():
            with torch.no_grad():
                for k, v in batch.items():
                    batch[k] = v.to(device)
                if data_args.encode_is_query:
                    model_output: EncoderOutput = model(query=batch)
                    encoded.append(model_output.q_reps.cpu().detach().numpy())
                else:
                    model_output: EncoderOutput = model(passage=batch)
                    encoded.append(model_output.p_reps.cpu().detach().numpy())

    # Merge encoding results
    if encoded:
        encoded = np.concatenate(encoded)
        logger.info(f"Process {process_id} encoding complete. Got {len(encoded)} vectors.")
        logger.info(f"Process {process_id} vectors shape: {encoded.shape}")
        logger.info(f"Process {process_id} number of lookup IDs: {len(lookup_indices)}")
    else:
        encoded = np.array([])
        logger.warning(f"Process {process_id} produced no encoded vectors")
    
    # Save temporary results
    temp_file = os.path.join(temp_dir, f"encoded_part_{process_id}.pkl")
    with open(temp_file, 'wb') as f:
        pickle.dump((encoded, lookup_indices), f)
    
    logger.info(f"Process {process_id} saved results to {temp_file}")
    return temp_file


def merge_encoded_results(temp_files: List[str], output_path: str) -> None:
    """Merge encoding results from multiple processes"""
    logger.info(f"Merging {len(temp_files)} encoded parts...")
    
    all_encoded = []
    all_lookup_indices = []
    
    for temp_file in temp_files:
        if os.path.exists(temp_file):
            with open(temp_file, 'rb') as f:
                encoded, lookup_indices = pickle.load(f)
                if len(encoded) > 0:
                    all_encoded.append(encoded)
                    all_lookup_indices.extend(lookup_indices)
            # Delete temporary file
            os.remove(temp_file)
        else:
            logger.warning(f"Temporary file {temp_file} not found, skipping...")
    
    if not all_encoded:
        raise ValueError("No valid encoded results found!")
    
    # Merge all encoding results
    final_encoded = np.concatenate(all_encoded)
    logger.info(f"Final encoding complete. Got {len(final_encoded)} vectors.")
    logger.info(f"Final vectors shape: {final_encoded.shape}")
    logger.info(f"Final number of lookup IDs: {len(all_lookup_indices)}")

    # Create and save FAISS index
    faiss_index = faiss.IndexFlatIP(final_encoded.shape[1])
    faiss_index.add(final_encoded)
    logger.info(f"Total vectors in index: {faiss_index.ntotal}")
        
    logger.info(f"Saving Faiss index to {output_path}")
    faiss.write_index(faiss_index, output_path)
    logger.info("Faiss index saved successfully.")


@torch.no_grad()
def main():
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        model_args, data_args, training_args = parser.parse_json_file(json_file=os.path.abspath(sys.argv[1]))
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()
        model_args: ModelArguments
        data_args: DataArguments
        training_args: TrainingArguments

    # Setup logging
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )

    # Get available GPUs
    available_gpus = get_available_gpus()
    num_gpus = len(available_gpus)
    
    # Auto-set number of processes
    if data_args.num_encoding_processes == 1 and num_gpus > 1:
        data_args.num_encoding_processes = num_gpus
        logger.info(f"Auto-detected {num_gpus} GPUs, setting num_encoding_processes to {num_gpus}")
    
    logger.info(f"Available GPUs: {available_gpus}")
    logger.info(f"Number of encoding processes: {data_args.num_encoding_processes}")
    
    # Validate arguments
    if data_args.num_encoding_processes <= 0:
        raise ValueError("num_encoding_processes must be greater than 0")
    
    # Set temporary directory
    if data_args.encoding_temp_dir is None:
        temp_dir = tempfile.mkdtemp(prefix="multiprocess_encoding_")
    else:
        temp_dir = data_args.encoding_temp_dir
        os.makedirs(temp_dir, exist_ok=True)
    
    logger.info(f"Using temporary directory: {temp_dir}")
    
    if data_args.num_encoding_processes == 1:
        # Single-process mode
        logger.info("Running in single-process mode")
        gpu_id = available_gpus[0] if available_gpus else 0
        temp_file = encode_worker(
            process_id=0,
            model_args=model_args,
            data_args=data_args,
            training_args=training_args,
            temp_dir=temp_dir,
            gpu_id=gpu_id
        )
        # Directly rename to final output
        shutil.move(temp_file, data_args.encode_output_path)
        logger.info(f"Encoding complete. Results saved to {data_args.encode_output_path}")
    else:
        # Multi-process mode
        logger.info("Running in multi-process mode")
        
        # Start multiple processes
        processes = []
        temp_files = []
        
        for i in range(data_args.num_encoding_processes):
            gpu_id = available_gpus[i % len(available_gpus)] if available_gpus else 0
            temp_file = os.path.join(temp_dir, f"encoded_part_{i}.pkl")
            temp_files.append(temp_file)
            
            p = mp.Process(
                target=encode_worker,
                args=(i, model_args, data_args, training_args, temp_dir, gpu_id)
            )
            processes.append(p)
            p.start()
            logger.info(f"Started process {i} on GPU {gpu_id}")
        
        # Wait for all processes to complete
        for i, p in enumerate(processes):
            p.join()
            logger.info(f"Process {i} completed")
        
        # Merge results
        merge_encoded_results(temp_files, data_args.encode_output_path)
        
        # Clean up temporary directory
        if data_args.encoding_temp_dir is None:
            shutil.rmtree(temp_dir)
            logger.info(f"Cleaned up temporary directory: {temp_dir}")
    
    return


if __name__ == "__main__":
    main()
