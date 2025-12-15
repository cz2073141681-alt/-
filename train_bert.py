import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset, DataLoader


# 自定义数据集类
class CommentDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


def train_bert_model():
    print("正在准备 BERT 训练数据...")
    df = pd.read_csv('ecommerce_comments.csv')
    texts = df['comment'].tolist()
    labels = df['sentiment'].tolist()

    train_texts, val_texts, train_labels, val_labels = train_test_split(texts, labels, test_size=0.2)

    # 加载预训练模型 (使用中文 BERT)
    model_name = 'bert-base-chinese'
    tokenizer = BertTokenizer.from_pretrained(model_name)
    model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)

    # 编码数据
    train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=64)
    val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=64)

    train_dataset = CommentDataset(train_encodings, train_labels)
    val_dataset = CommentDataset(val_encodings, val_labels)

    # 训练参数设置
    training_args = TrainingArguments(
        output_dir='./bert_results',
        num_train_epochs=1,  # 演示仅训练1轮，实际可设为3
        per_device_train_batch_size=2,  # 显存小则调小此数
        per_device_eval_batch_size=8,
        logging_dir='./logs',
        logging_steps=10,
        eval_strategy="epoch"  # 每个epoch结束后评估

    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset
    )

    print("开始微调 BERT 模型（可能需要较长时间）...")
    trainer.train()

    # 保存微调后的模型
    model.save_pretrained("./my_bert_model")
    tokenizer.save_pretrained("./my_bert_model")
    print("BERT 模型已保存至 ./my_bert_model")


if __name__ == "__main__":
    try:
        train_bert_model()
    except Exception as e:
        print(f"训练出错 (可能是显存不足或未安装Torch): {e}")