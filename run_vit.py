import argparse
import logging
from tqdm.auto import tqdm
from transformers import (
    ViTForImageClassification,
    SchedulerType,
    get_scheduler,
)
import utils
from avalanche.evaluation.metrics.accuracy import Accuracy
from vtab import *
from utils_quant import weight_quant_fn
import torch
import torch.nn as nn
import torch.optim as optim


device = torch.device(0)
DEBUG = False


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_layer_svd(model, allow_name, num_bits=2):
    out = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and any(key in name for key in allow_name):
            W = module.weight.data
            QW = weight_quant_fn(W, num_bits=num_bits)
            R = (W - QW).detach().cpu()
            U, S, Vh = torch.linalg.svd(R, full_matrices=False)
            out[name] = (W.shape[0], W.shape[1], S.cpu(), U.cpu(), Vh.cpu())
    return out


def dynamic_rank_allocation(svd_dict, total_params, r_min=8, r_max=48, temp=1.0):
    energies = {name: float((S ** 2).sum()) for name, (_, _, S, _, _) in svd_dict.items()}
    names = list(energies.keys())
    energy_vals = np.array([energies[name] for name in names], dtype=np.float64)

    scores = energy_vals / (np.max(energy_vals) + 1e-8)
    weights = np.exp(scores / temp)
    weights = weights / weights.sum()

    layer_shapes = {name: (in_dim, out_dim) for name, (out_dim, in_dim, _, _, _) in svd_dict.items()}
    layer_factors = np.array([layer_shapes[name][0] + layer_shapes[name][1] for name in names])  # in + out

    raw_params = weights * total_params
    raw_ranks = raw_params / layer_factors
    clipped_ranks = np.clip(np.round(raw_ranks), r_min, r_max)

    current_params = np.sum(clipped_ranks * layer_factors)
    diff = int(total_params - current_params)

    residuals = raw_ranks - clipped_ranks
    sorted_idx = np.argsort(-residuals if diff > 0 else residuals)

    for i in sorted_idx:
        if diff == 0:
            break
        potential_r = clipped_ranks[i] + (1 if diff > 0 else -1)
        if r_min <= potential_r <= r_max:
            clipped_ranks[i] = potential_r
            diff -= layer_factors[i] if diff > 0 else -layer_factors[i]

    final_alloc = {name: int(r) for name, r in zip(names, clipped_ranks)}
    return final_alloc


def sample_from_dataloader_distribution(dataloader, num_samples, num_strata=10):
    all_inputs = []
    all_labels = []

    for inputs, labels in dataloader:
        all_inputs.append(inputs)
        all_labels.append(labels)

    all_inputs = torch.cat(all_inputs)
    all_labels = torch.cat(all_labels)

    strata = [all_inputs[all_labels == i] for i in range(num_strata)]

    sampled_inputs = []
    remaining_samples = num_samples

    # 初步采样
    for stratum in strata:
        if len(stratum) > 0:
            num_samples_per_stratum = remaining_samples // num_strata
            indices = random.sample(range(len(stratum)), min(num_samples_per_stratum, len(stratum)))
            sampled_inputs.append(stratum[indices])
            remaining_samples -= len(indices)
        num_strata -= 1

    if remaining_samples > 0 and num_strata > 0:
        for _ in range(remaining_samples):
            selected_stratum = random.choice([stratum for stratum in strata if len(stratum) > 0])
            index = random.choice(range(len(selected_stratum)))
            sampled_inputs.append(selected_stratum[index].unsqueeze(0))

    sampled_inputs = torch.cat(sampled_inputs)
    return sampled_inputs


def optimize_lora_weights(model, calibration, target, learning_rate=1e-3, batch_size=64):
    model.train()
    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": 1e-4,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = optim.AdamW(optimizer_grouped_parameters, lr=learning_rate)
    criterion = nn.MSELoss()

    num_samples = calibration.size(0)
    num_batches = (num_samples + batch_size - 1) // batch_size

    for i in range(num_batches):
        start = i * batch_size
        end = min((i + 1) * batch_size, num_samples)

        inputs = calibration[start:end]
        targets = target[start:end]

        outputs = model(inputs).logits

        loss = criterion(outputs, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # 清理内存
    del calibration, target, outputs, loss
    torch.cuda.empty_cache()


@torch.no_grad()
def test(model, dl):
    model.eval()
    acc = Accuracy()
    model = model.to(device)
    for batch in dl:
        x, y = batch[0].to(device), batch[1].to(device)
        out = model(x).logits
        acc.update(out.argmax(dim=1).view(-1), y)

    return acc.result()


def parse_args():
    parser = argparse.ArgumentParser(description="Finetune a transformers model on a text classification task")
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        help="Path to pretrained model or model identifier from huggingface.co/models.",
        required=True,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="A seed for reproducible training.")
    parser.add_argument(
        "--sample_batch_size",
        type=int,
        default=128,
        help="Batch size for the calibration dataset.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        choices=['svhn', 'sun397', 'smallnorb_ele', 'smallnorb_azi',
                'resisc45', 'patch_camelyon', 'oxford_iiit_pet', 'oxford_flowers102',
                'kitti', 'eurosat', 'dtd', 'dsprites_ori', 'dsprites_loc', 'dmlab',
                'diabetic_retinopathy', 'clevr_dist', 'clevr_count', 'cifar', 'caltech101'],
        default='svhn', help="A dataset for fine-tuning model.")
    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=32,
        help="Batch size (per device) for the training dataloader.",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=32,
        help="Batch size (per device) for the evaluation dataloader.",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-3,
        help="Initial learning rate (after the potential warmup period) to use.",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-4,
        help="Weight decay to use.")
    parser.add_argument(
        "--num_train_epochs",
        type=int,
        default=3,
        help="Total number of training epochs to perform.")
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Total number of training steps to perform. If provided, overrides num_train_epochs.",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=SchedulerType,
        default="cosine",
        help="The scheduler type to use.",
        choices=["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"],
    )
    parser.add_argument(
        "--num_warmup_steps",
        type=int,
        default=0,
        help="Number of steps for the warmup in the lr scheduler."
    )
    parser.add_argument("--output_dir", type=str, default=None, help="Where to store the final model.")

    #############################
    #    Experiment Argument    #
    #############################
    parser.add_argument("--reduced_rank", type=float,  default=32,
                        help="rank of low rank adapters")
    parser.add_argument("--int_bit", type=int,  default=2, help="integer bit")
    parser.add_argument("--quant_method", type=str, default="uniform", help="quantization method used")
    parser.add_argument("--num_iter", type=int, default="5", help="The number of iterations")

    args = parser.parse_args()

    return args


def main():
    args = parse_args()

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )

    if args.seed is not None:
        set_seed(args.seed)
    if args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)
    # load_dataset
    train_dl, test_dl = get_data(args.dataset, train_batch_size=args.train_batch_size,
                                 eval_batch_size=args.eval_batch_size)

    num_classes = get_classes_num(args.dataset)

    model = ViTForImageClassification.from_pretrained(args.model_name_or_path, num_labels=num_classes, ignore_mismatched_sizes=True)
    allow_name = ['query', 'key', 'value',
                  'q_proj', 'k_proj', 'v_proj',
                  'query_proj', 'key_proj', 'value_proj',
                  'out_proj', 'dense', 'attention', 'fc1', 'fc2', 'dense']
    block_name = ['pooler', 'classifier', 'LayerNorm']
    model = model.to(device)

    calibration = sample_from_dataloader_distribution(train_dl, args.sample_batch_size, num_strata=num_classes)
    calibration = calibration.to(device)
    with torch.no_grad():
        target = model(calibration).logits

    svd_dict = compute_layer_svd(model, allow_name, num_bits=2)
    r0 = args.reduced_rank
    total_params = r0 * sum(in_dim + out_dim for (out_dim, in_dim, _, _, _) in svd_dict.values())
    layer_to_rank = dynamic_rank_allocation(
        svd_dict,
        total_params=total_params,
        r_min=int(0.5 * r0),
        r_max=int(1.5 * r0)
    )
    utils.replace_module(model, allow_name=allow_name, block_name=block_name,
                         reduced_rank=layer_to_rank, quant_method=args.quant_method, int_bit=args.int_bit,
                         args=args)

    utils.show_model_stats(model, mark_only_lora_as_trainable=True)
    optimize_lora_weights(model, calibration.to(device), target, learning_rate=1e-3)

    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.learning_rate)

    args.max_train_steps = args.num_train_epochs * len(train_dl)

    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=args.num_warmup_steps,
        num_training_steps=args.max_train_steps,
    )

    print("***** Running training *****")
    print(f"  Num examples = {len(train_dl)}")
    print(f"  Num Epochs = {args.num_train_epochs}")
    print(f"  Instantaneous batch size per device = {args.train_batch_size}")
    print(f"  Total optimization steps = {args.max_train_steps}")
    # Only show the progress bar once on each machine.
    progress_bar = tqdm(range(args.max_train_steps))
    completed_steps = 0
    starting_epoch = 0

    for epoch in range(starting_epoch, args.num_train_epochs):
        model.train()
        for step, batch in enumerate(train_dl):
            inputs, labels = batch[0].to(device), batch[1].to(device)
            outputs = model(inputs, labels=labels)
            loss = outputs.loss
            loss.backward()

            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()
            progress_bar.update(1)
            completed_steps += 1

            if completed_steps >= args.max_train_steps:
                break

            if completed_steps % 100 == 0:
                print(f"The current loss is {loss}")
    model.eval()
    evaluation = test(model, test_dl)
    print(f"accuracy: {evaluation}")


if __name__ == "__main__":
    main()
