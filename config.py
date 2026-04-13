import torch


class Config:
    # 数据路径
    train_path = "data/train.txt"
    val_path = "data/val.txt"
    test_path = "data/test.txt"

    # 输出路径
    checkpoint_dir = "checkpoints"
    best_model_path = "checkpoints/best_model.pt"
    output_dir = "outputs"
    result_path = "outputs/test_results.txt"

    # 特殊符号
    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    BOS_TOKEN = "<bos>"
    EOS_TOKEN = "<eos>"

    # 随机种子
    seed = 42

    # ====== CPU友好配置（重点） ======
    batch_size = 16
    epochs = 15

    # ====== 数据 ======
    max_len = 60
    min_freq = 2

    # ====== 模型（降维） ======
    d_model = 128
    nhead = 4
    num_encoder_layers = 2
    num_decoder_layers = 2
    dim_feedforward = 256
    dropout = 0.1

    # ====== 训练 ======
    lr = 3e-4
    weight_decay = 1e-4
    label_smoothing = 0.1
    grad_clip = 1.0
    warmup_steps = 1000

    # ====== 设备自动选择 ======
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    # ====== 推理 ======
    max_decode_len = 60
    beam_size = 3
    length_penalty = 0.7
    no_repeat_ngram_size = 2