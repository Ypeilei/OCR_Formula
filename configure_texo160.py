"""Texo 160 词元、60 轮 FP32 蒸馏的本地配置生成器。

在本地设置下列环境变量并运行本脚本，再用 torchrun 启动 train_texo160_kd.py。
TEXO_EXPERIMENT 默认指向脚本目录。UNIMERNET_ROOT 指向教师源码目录。
TEXO_SOURCE 指向包含 texo 包的原实验源码目录。教师配置需自行指定本地词典。
导出时另设 TEXO_EXPORT_DIR 和 TEXO_CHECKPOINT（原实验选用 best_token_ed.ckpt），
先运行 export_texo160_source.py，再运行 export_texo160_cache.py。
仅使用可信检查点。数据、缓存、词表、模型权重和外部依赖均需另行准备。
"""
import json
import os
from pathlib import Path

PATHS = {'cache': 'TEXO_CACHE',
 'dictionary': 'TEXO_DICT',
 'output': 'TEXO_OUTPUT',
 'source_frozen': 'TEXO_SOURCE',
 'teacher_checkpoint': 'TEXO_TEACHER_CHECKPOINT',
 'teacher_config': 'TEXO_TEACHER_CONFIG',
 'test_index': 'TEXO_TEST_INDEX',
 'test_root': 'TEXO_TEST_ROOT',
 'train_root': 'TEXO_TRAIN_ROOT'}

def build_config():
    cfg = {'student_config': {'encoder': {'model_type': 'my_hgnetv2',
                                    'stem_channels': [3, 32, 48],
                                    'stage_config': {'stage1': [48,
                                                                48,
                                                                128,
                                                                1,
                                                                6,
                                                                3,
                                                                False,
                                                                False],
                                                     'stage2': [128,
                                                                96,
                                                                512,
                                                                1,
                                                                6,
                                                                3,
                                                                True,
                                                                False],
                                                     'stage3': [512,
                                                                192,
                                                                1024,
                                                                3,
                                                                6,
                                                                5,
                                                                True,
                                                                True],
                                                     'stage4': [1024,
                                                                384,
                                                                2048,
                                                                1,
                                                                6,
                                                                5,
                                                                True,
                                                                True]},
                                    'hidden_size': 2048,
                                    'pretrained': '',
                                    'freeze': False},
                        'decoder': {'model_type': 'mbart',
                                    'vocab_size': 160,
                                    'max_position_embeddings': 1027,
                                    'd_model': 384,
                                    'decoder_layers': 2,
                                    'decoder_attention_heads': 16,
                                    'decoder_ffn_dim': 1536,
                                    'bos_token_id': 0,
                                    'pad_token_id': 1,
                                    'eos_token_id': 2,
                                    'decoder_start_token_id': 0,
                                    'forced_eos_token_id': 2,
                                    'layer_norm_eps': 1e-05,
                                    'is_decoder': True,
                                    'is_encoder_decoder': False,
                                    'add_cross_attention': True,
                                    'scale_embedding': True,
                                    'tie_word_embeddings': False},
                        'pretrained': None},
     'student_from_scratch': True,
     'teacher_epoch': 59,
     'epochs': 60,
     'seed': 42,
     'temperature': 2.0,
     'kd_weight': 0.5,
     'learning_rate': 0.0001,
     'min_lr': 1e-06,
     'warmup_ratio': 0.05,
     'weight_decay': 0.05,
     'betas': [0.9, 0.999],
     'batch_size': 128,
     'eval_batch_size': 32,
     'num_workers': 1,
     'image_size': [192, 672],
     'generation_max_new_tokens': 256,
     'generation_num_beams': 1,
     'student_precision': 'fp32',
     'teacher_precision': 'fp32',
     'checkpoint_selection': 'combined_32739_ExpRate',
     'separate_best_token_ed': True,
     'gradient_clip': 1.0,
     'train_count': 1168984,
     'test_count': 32739,
     'tf32': False}
    cfg["experiment"] = str(Path(os.getenv("TEXO_EXPERIMENT", Path(__file__).parent)).resolve())
    for key, env in PATHS.items():
        cfg[key] = str(Path(os.environ[env]).expanduser().resolve())
    cfg["student_config"]["tokenizer_path"] = cfg["dictionary"]
    return cfg

if __name__ == "__main__":
    config = build_config()
    dest = Path(config["experiment"]) / "config.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf-8") as stream:
        json.dump(config, stream, indent=2)
