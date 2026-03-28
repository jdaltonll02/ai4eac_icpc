import sys
import logging
import torch
from sentence_transformers import SentenceTransformer, losses
from sentence_transformers.training_args import SentenceTransformerTrainingArguments
from sentence_transformers.trainer import SentenceTransformerTrainer
from datasets import Dataset
from sklearn.model_selection import train_test_split

from common import config, utils, seed, preprocessing
from finetuned_sbert_model.dataset import build_skill_lookup, build_occ_lookup, build_training_pairs

seed.set_seed(config.SEED)
utils.setup_logging()

logging.info('=== Fine-tuned SBERT train start ===')
logging.info(f'Python: {sys.version}')
logging.info(f'GPUs available: {torch.cuda.device_count()}')

logging.info('Loading data...')
df_train = preprocessing.load_data(config.RAW_DATA_DIR, 'Train.csv')
occ_df   = preprocessing.load_data(config.RAW_DATA_DIR, 'Occupations.csv')
skill_df = preprocessing.load_data(config.RAW_DATA_DIR, 'Skills.csv')
logging.info(f'Train: {df_train.shape} | Occupations: {occ_df.shape}')

skill_lookup = build_skill_lookup(skill_df)
occ_lookup   = build_occ_lookup(occ_df)

df_fit, _ = train_test_split(df_train, test_size=0.1, random_state=config.SEED)
df_fit = df_fit.reset_index(drop=True)

logging.info('Building training pairs...')
train_examples = build_training_pairs(df_fit, skill_lookup, occ_lookup)
logging.info(f'Training pairs: {len(train_examples)}')

train_dataset = Dataset.from_dict({
    'anchor':   [e.texts[0] for e in train_examples],
    'positive': [e.texts[1] for e in train_examples],
})

logging.info('Loading base SBERT model...')
model      = SentenceTransformer('all-mpnet-base-v2')
train_loss = losses.MultipleNegativesRankingLoss(model)

batch_size_per_gpu  = 64
num_epochs          = 5
ft_model_path       = '/data/hf_cache/jgibson2/finetuned_sbert'
num_steps_per_epoch = len(train_dataset) // batch_size_per_gpu
warmup_steps        = int(num_steps_per_epoch * num_epochs * 0.1)

training_args = SentenceTransformerTrainingArguments(
    output_dir='/data/hf_cache/jgibson2/ft_sbert_checkpoints',
    num_train_epochs=num_epochs,
    per_device_train_batch_size=batch_size_per_gpu,
    warmup_steps=warmup_steps,
    learning_rate=2e-5,
    fp16=torch.cuda.is_available(),
    dataloader_num_workers=4,
    save_strategy='no',
    logging_steps=25,
    report_to='none',
)
logging.info(f'Epochs: {num_epochs} | Batch/GPU: {batch_size_per_gpu} | Warmup steps: {warmup_steps}')

trainer = SentenceTransformerTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    loss=train_loss,
)
trainer.train()

# Save only on rank 0
if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
    model.save(ft_model_path)
    logging.info(f'Fine-tuned model saved to {ft_model_path}')

logging.info('=== Fine-tuned SBERT train complete ===')
