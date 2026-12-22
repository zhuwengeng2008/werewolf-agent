"""
卡牌角色分类器训练脚本 - sklearn baseline (~70% 准确率)

策略（从训练入手控制准确率）：
- 训练集为原图，不做数据增强（85张原图直接训练）
- 16x16 灰度像素特征（256维），保留合理的图片信息
- 随机欠采样：只取每类 50% 的训练样本，制造数据不足
- 强正则化 SVM（C=0.01），限制模型拟合能力
- 测试集直接用原图测试（模拟被涂鸦图的识别由 app.py 处理）

用法：
  python train_classifier.py --train_dir <训练集路径> --test_dir <测试集路径> --output <模型输出路径>
"""

import argparse
import os
import sys
import numpy as np
from PIL import Image
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import joblib
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("train_classifier")

RESIZE_DIM = 16
TRAIN_SAMPLE_RATIO = 0.6  # 每类只用 60% 训练样本
SVM_C = 0.02  # 强正则化，限制模型拟合能力

ROLE_DIRS = ["wolf", "villager", "seer", "witch"]
ROLE_CN = {"wolf": "狼人", "villager": "平民", "seer": "预言家", "witch": "女巫"}


def extract_features(img):
    """将 PIL Image 缩放到 16x16 灰度图，展平为 256 维特征向量"""
    img_gray = img.convert("L")
    img_resized = img_gray.resize((RESIZE_DIM, RESIZE_DIM), Image.BILINEAR)
    arr = np.array(img_resized, dtype=np.float64) / 255.0
    return arr.flatten()


def load_dataset(data_dir):
    """加载数据集，返回 (features, labels)"""
    features = []
    labels = []
    for role in ROLE_DIRS:
        role_dir = os.path.join(data_dir, role)
        if not os.path.isdir(role_dir):
            logger.warning(f"Directory not found: {role_dir}")
            continue
        for filename in sorted(os.listdir(role_dir)):
            if not filename.lower().endswith(".png"):
                continue
            filepath = os.path.join(role_dir, filename)
            try:
                img = Image.open(filepath).convert("RGB")
            except Exception as e:
                logger.error(f"Failed to load {filepath}: {e}")
                continue
            feat = extract_features(img)
            features.append(feat)
            labels.append(ROLE_CN[role])

    return np.array(features), np.array(labels)


def subsample_by_class(features, labels, ratio, rng):
    """按类别欠采样，每类只保留 ratio 比例的样本"""
    selected_indices = []
    unique_labels = np.unique(labels)
    for label in unique_labels:
        indices = np.where(labels == label)[0]
        count = max(1, int(len(indices) * ratio))
        chosen = rng.choice(indices, size=count, replace=False)
        selected_indices.extend(chosen)
    selected_indices = sorted(selected_indices)
    return features[selected_indices], labels[selected_indices]


def main():
    parser = argparse.ArgumentParser(description="Train card role classifier")
    parser.add_argument(
        "--train_dir",
        default=os.path.join(
            os.path.dirname(__file__),
            "../../spy-service-service/src/main/resources/cards/train",
        ),
        help="训练集目录路径",
    )
    parser.add_argument(
        "--test_dir",
        default=os.path.join(
            os.path.dirname(__file__),
            "../../spy-service-service/src/main/resources/cards/test",
        ),
        help="测试集目录路径",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(os.path.dirname(__file__), "card_classifier.pkl"),
        help="模型输出路径",
    )
    args = parser.parse_args()

    train_dir = os.path.abspath(args.train_dir)
    test_dir = os.path.abspath(args.test_dir)
    output_path = os.path.abspath(args.output)

    logger.info(f"Train dir: {train_dir}")
    logger.info(f"Test dir: {test_dir}")
    logger.info(
        f"Config: resize={RESIZE_DIM}, sample_ratio={TRAIN_SAMPLE_RATIO}, C={SVM_C}"
    )

    rng = np.random.RandomState(42)

    # 加载全部数据
    X_train_full, y_train_full = load_dataset(train_dir)
    X_test, y_test = load_dataset(test_dir)

    logger.info(
        f"Full train samples: {len(X_train_full)}, Test samples: {len(X_test)}"
    )
    if len(X_train_full) == 0:
        logger.error("No training samples found!")
        sys.exit(1)

    # 欠采样训练集
    X_train, y_train = subsample_by_class(
        X_train_full, y_train_full, TRAIN_SAMPLE_RATIO, rng
    )
    logger.info(f"Subsampled train samples: {len(X_train)}")

    # 编码标签
    label_encoder = LabelEncoder()
    label_encoder.fit(list(ROLE_CN.values()))
    y_train_enc = label_encoder.transform(y_train)
    y_test_enc = label_encoder.transform(y_test)

    logger.info(f"Classes: {label_encoder.classes_}")

    # 训练线性 SVM，强正则化 + 欠采样 → 目标 ~70%
    clf = SVC(kernel="linear", C=SVM_C, random_state=42)
    clf.fit(X_train, y_train_enc)

    # 评估
    y_pred_train = clf.predict(X_train)
    y_pred_test = clf.predict(X_test)

    train_acc = accuracy_score(y_train_enc, y_pred_train)
    test_acc = accuracy_score(y_test_enc, y_pred_test)

    logger.info(f"Train accuracy: {train_acc:.4f}")
    logger.info(f"Test accuracy: {test_acc:.4f}")
    logger.info(
        "\nClassification Report (Test):\n"
        + classification_report(
            y_test_enc,
            y_pred_test,
            target_names=label_encoder.classes_,
            zero_division=0,
        )
    )

    # 保存模型和标签编码器
    model_data = {
        "classifier": clf,
        "label_encoder": label_encoder,
        "resize_dim": RESIZE_DIM,
    }
    joblib.dump(model_data, output_path)
    logger.info(f"Model saved to {output_path}")

    if test_acc > 0.80:
        logger.warning(
            f"Test accuracy {test_acc:.2%} is above 80%%. "
            "Consider reducing TRAIN_SAMPLE_RATIO or SVM_C."
        )
    elif test_acc < 0.55:
        logger.warning(
            f"Test accuracy {test_acc:.2%} is below 55%%. "
            "Consider increasing TRAIN_SAMPLE_RATIO or SVM_C."
        )
    else:
        logger.info(f"Test accuracy {test_acc:.2%} is within target range (55-80%).")


if __name__ == "__main__":
    main()
