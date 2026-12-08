# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import argparse
import json
import os
import shutil
from contextlib import nullcontext

import torch
from accelerate import Accelerator
from dataset import TTSDataset
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
from safetensors.torch import save_file
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoConfig

target_speaker_embedding = None
def train():
    global target_speaker_embedding

    parser = argparse.ArgumentParser()
    parser.add_argument("--init_model_path", type=str, default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--output_model_path", type=str, default="output")
    parser.add_argument("--train_jsonl", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--speaker_name", type=str, default="speaker_test")
    args = parser.parse_args()

    accelerator = Accelerator(gradient_accumulation_steps=4, mixed_precision="bf16", log_with="tensorboard", project_dir=args.output_model_path)

    MODEL_PATH = args.init_model_path

    qwen3tts = Qwen3TTSModel.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    config = AutoConfig.from_pretrained(MODEL_PATH)

    train_data = open(args.train_jsonl).readlines()
    train_data = [json.loads(line) for line in train_data]
    dataset = TTSDataset(train_data, qwen3tts.processor, config)
    train_dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=dataset.collate_fn)

    optimizer = AdamW(qwen3tts.model.parameters(), lr=args.lr, weight_decay=0.01)

    model, optimizer, train_dataloader = accelerator.prepare(
        qwen3tts.model, optimizer, train_dataloader
    )

    num_epochs = args.num_epochs
    model.train()

    for epoch in range(num_epochs):
        for step, batch in enumerate(train_dataloader):
            if epoch == 0 and step == 0 and model.device.type == "cuda":
                if os.getenv("QWEN_TTS_FUSED_ADAMW") == "1":
                    for group in optimizer.param_groups:
                        group["fused"] = True
                if os.getenv("QWEN_TTS_NONBLOCKING_BATCHES") == "1" and hasattr(train_dataloader, "_non_blocking"):
                    # DataLoaderShard prepares the next host batch after enqueuing this transfer.
                    train_dataloader._non_blocking = True
                if os.getenv("QWEN_TTS_HOST_SFT_MASKS") == "1" and accelerator.num_processes == 1:
                    from accelerate.data_loader import DataLoaderShard

                    if isinstance(train_dataloader, DataLoaderShard):
                        # The first batch is already on the device. Place subsequent batches
                        # after deriving their variable-length indices from the host masks.
                        train_dataloader.device = None
                if os.getenv("QWEN_TTS_PACK_QKV") == "1" and accelerator.num_processes == 1:
                    from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSAttention, Qwen3TTSTalkerAttention
                    from qwen_tts.core.models.packed_qkv import pack_qkv_weights

                    for module in model.modules():
                        if isinstance(module, (Qwen3TTSAttention, Qwen3TTSTalkerAttention)):
                            pack_qkv_weights(module)
                if os.getenv("QWEN_TTS_BATCH_PREDICTOR_HEADS") == "1" and accelerator.num_processes == 1:
                    from qwen_tts.core.models.packed_qkv import pack_projection_weights

                    predictor = model.talker.code_predictor
                    predictor._sft_packed_output_heads = pack_projection_weights(predictor.lm_head)

            with accelerator.accumulate(model):
                prepare_masks = os.getenv("QWEN_TTS_PREPARE_SFT_MASKS") == "1"
                if prepare_masks:
                    # The collator reserves the final slot for EOS or padding.
                    frame_batch, frame_position = batch['codec_mask'].nonzero(as_tuple=True)
                    sequence_length = batch['codec_mask'].shape[1]
                    codec_indices = frame_batch * sequence_length + frame_position
                    hidden_indices = frame_batch * (sequence_length - 1) + frame_position

                packed_attention = None
                if prepare_masks and model.talker.model.packed_training_graph_tokens:
                    query_mask = batch['attention_mask'][:, :-1]
                    query_indices = query_mask.flatten().nonzero().flatten()
                    ends = query_mask.sum(dim=1, dtype=torch.int32).cumsum(dim=0, dtype=torch.int32)
                    packed_attention = query_indices, torch.cat((ends.new_zeros(1), ends))

                text_row_map = None
                if os.getenv("QWEN_TTS_ROW_TEXT_GRADIENTS") == "1" and accelerator.num_processes == 1:
                    text_row_map = torch.unique(batch['input_ids'][:, :, 0], sorted=True, return_inverse=True)

                if os.getenv("QWEN_TTS_HOST_SFT_MASKS") == "1" and batch['input_ids'].device.type == "cpu":
                    from accelerate.utils import send_to_device

                    device = model.device
                    batch = send_to_device(batch, device, non_blocking=True)
                    if prepare_masks:
                        codec_indices, hidden_indices, packed_attention = send_to_device(
                            (codec_indices, hidden_indices, packed_attention), device, non_blocking=True,
                        )
                    if text_row_map is not None:
                        text_row_map = send_to_device(text_row_map, device, non_blocking=True)

                input_ids = batch['input_ids']
                codec_ids = batch['codec_ids']
                ref_mels = batch['ref_mels']
                text_embedding_mask = batch['text_embedding_mask']
                codec_embedding_mask = batch['codec_embedding_mask']
                attention_mask = batch['attention_mask']
                codec_0_labels = batch['codec_0_labels']
                codec_mask = batch['codec_mask']

                speaker_context = torch.no_grad() if os.getenv("QWEN_TTS_SPEAKER_GRAPH") == "1" else nullcontext()
                with speaker_context:
                    speaker_embedding = model.speaker_encoder(ref_mels.to(model.device).to(model.dtype)).detach()
                if target_speaker_embedding is None:
                    target_speaker_embedding = speaker_embedding

                input_text_ids = input_ids[:, :, 0]
                input_codec_ids = input_ids[:, :, 1]

                text_embedding = model.talker.model.text_embedding
                if text_row_map is None:
                    input_text_embedding = text_embedding(input_text_ids)
                else:
                    input_text_embedding = text_embedding(input_text_ids, text_row_map)
                input_text_embedding = input_text_embedding * text_embedding_mask
                input_codec_embedding = model.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
                input_codec_embedding[:, 6, :] = speaker_embedding

                input_embeddings = input_text_embedding + input_codec_embedding

                frame_codec_embeddings = None
                if prepare_masks and os.getenv("QWEN_TTS_REUSE_CODEC_EMBEDDINGS") == "1":
                    talker_codec_ids = codec_ids.flatten(0, 1).index_select(0, codec_indices)
                    flat_embeddings = input_embeddings.flatten(0, 1)
                    frame_embeddings = flat_embeddings.index_select(0, codec_indices)
                    # Codec-mask positions are already valid entries of the main codec embedding.
                    frame_codec_embeddings = [input_codec_embedding.flatten(0, 1).index_select(0, codec_indices)]
                    for i in range(1, 16):
                        codec_i_embedding = model.talker.code_predictor.get_input_embeddings()[i - 1](
                            talker_codec_ids[:, i],
                        )
                        frame_codec_embeddings.append(codec_i_embedding)
                        frame_embeddings = frame_embeddings + codec_i_embedding
                    input_embeddings = flat_embeddings.index_copy(0, codec_indices, frame_embeddings).view_as(
                        input_embeddings,
                    )
                else:
                    for i in range(1, 16):
                        codec_i_embedding = model.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
                        codec_i_embedding = codec_i_embedding * codec_mask.unsqueeze(-1)
                        input_embeddings = input_embeddings + codec_i_embedding

                only_final_state = os.getenv("QWEN_TTS_LAST_HIDDEN_STATE") == "1"
                outputs = model.talker(
                    inputs_embeds=input_embeddings[:, :-1, :],
                    attention_mask=attention_mask[:, :-1],
                    labels=codec_0_labels[:, 1:],
                    output_hidden_states=not only_final_state,
                    return_last_hidden_state=only_final_state,
                    use_cache=False if model.talker.model.training_graph_tokens or packed_attention is not None else None,
                    attention_mask_is_right_padded=prepare_masks,
                    packed_attention=packed_attention,
                )

                hidden_states = outputs.last_hidden_state if only_final_state else outputs.hidden_states[0][-1]
                if prepare_masks:
                    talker_hidden_states = hidden_states.flatten(0, 1).index_select(0, hidden_indices)
                    if frame_codec_embeddings is None:
                        talker_codec_ids = codec_ids.flatten(0, 1).index_select(0, codec_indices)
                else:
                    talker_hidden_states = hidden_states[codec_mask[:, :-1]]
                    talker_codec_ids = codec_ids[codec_mask]

                sub_talker_logits, sub_talker_loss = model.talker.forward_sub_talker_finetune(
                    talker_codec_ids, talker_hidden_states, codec_embeddings=frame_codec_embeddings,
                )

                loss = outputs.loss + 0.3 * sub_talker_loss

                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(model.parameters(), 1.0)

                optimizer.step()
                optimizer.zero_grad()

            if os.getenv("QWEN_TTS_ASYNC_LOSS_LOG") == "1" and loss.is_cuda:
                if epoch == 0 and step == 0:
                    from collections import deque

                    pending_losses = deque()
                if step % 10 == 0:
                    host_loss = torch.empty_like(loss, device="cpu", pin_memory=True)
                    host_loss.copy_(loss.detach(), non_blocking=True)
                    ready = torch.cuda.Event()
                    ready.record(torch.cuda.current_stream(loss.device))
                    pending_losses.append((epoch, step, host_loss, ready))

                flush = accelerator.gradient_state.end_of_dataloader
                while pending_losses and (flush or pending_losses[0][3].query()):
                    logged_epoch, logged_step, host_loss, ready = pending_losses.popleft()
                    if flush:
                        ready.synchronize()
                    accelerator.print(f"Epoch {logged_epoch} | Step {logged_step} | Loss: {host_loss.item():.4f}")
            elif step % 10 == 0:
                accelerator.print(f"Epoch {epoch} | Step {step} | Loss: {loss.item():.4f}")

        if accelerator.is_main_process:
            output_dir = os.path.join(args.output_model_path, f"checkpoint-epoch-{epoch}")
            shutil.copytree(MODEL_PATH, output_dir, dirs_exist_ok=True)

            input_config_file = os.path.join(MODEL_PATH, "config.json")
            output_config_file = os.path.join(output_dir, "config.json")
            with open(input_config_file, 'r', encoding='utf-8') as f:
                config_dict = json.load(f)
            config_dict["tts_model_type"] = "custom_voice"
            talker_config = config_dict.get("talker_config", {})
            talker_config["spk_id"] = {
                args.speaker_name: 3000
            }
            talker_config["spk_is_dialect"] = {
                args.speaker_name: False
            }
            config_dict["talker_config"] = talker_config

            with open(output_config_file, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=2, ensure_ascii=False)

            unwrapped_model = accelerator.unwrap_model(model)
            state_dict = {k: v.detach().to("cpu") for k, v in unwrapped_model.state_dict().items()}

            drop_prefix = "speaker_encoder"
            keys_to_drop = [k for k in state_dict.keys() if k.startswith(drop_prefix)]
            for k in keys_to_drop:
                del state_dict[k]

            weight = state_dict['talker.model.codec_embedding.weight']
            state_dict['talker.model.codec_embedding.weight'][3000] = target_speaker_embedding[0].detach().to(weight.device).to(weight.dtype)
            save_path = os.path.join(output_dir, "model.safetensors")
            save_file(state_dict, save_path)

if __name__ == "__main__":
    train()
