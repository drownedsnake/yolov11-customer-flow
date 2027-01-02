"""Equal class exposure during training. Report each class at the deployed threshold."""
import numpy as np


def balanced_batches(y, train, rng, half=24):
    """Cover majority once. Shuffle and repeat minority only in the training fold."""
    labels = np.asarray(y)[train]
    groups = [np.asarray(train)[labels == tag] for tag in (0, 1)]
    length = max(map(len, groups))
    if half < 1 or min(map(len, groups)) == 0:
        raise ValueError("训练集须同时含有男、女样本。")
    def shuffled(ids):
        return np.concatenate([rng.permutation(ids) for _ in range((length+len(ids)-1)//len(ids))])[:length]
    left, right = map(shuffled, groups)
    for pos in range(0, length, half):
        yield rng.permutation(np.r_[left[pos:pos+half], right[pos:pos+half]])


def evaluate(labels, probability, threshold=.70, quality=None):
    """Use 1 for the male label. Treat abstention separately, never as a negative."""
    labels = np.asarray(labels)
    p = np.asarray(probability, dtype=float).reshape(-1)
    if labels.shape != p.shape or not np.isin(labels, [0, 1]).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("无效的验证标签或模型输出。")
    if quality is not None:
        p = .5 + (p-.5)*np.asarray(quality)
    verdict = np.where(p >= threshold, 1, np.where(p <= 1-threshold, 0, -1))
    result = {}
    for code, key in enumerate(("female", "male")):
        rows = verdict[labels == code]
        total = len(rows)
        if not total:
            raise ValueError("验证集须同时含有男、女样本。")
        correct, wrong = int(sum(rows == code)), int(sum(rows == 1-code))
        result[key] = dict(total=total, correct=correct, wrong=wrong, unknown=total-correct-wrong,
                           recall=correct/total)
    result["balanced_recall"] = (result["male"]["recall"]+result["female"]["recall"])/2
    return result


def approval(before, after, decreased, grouped):
    if not grouped:
        return False, "训练与验证来自同一录像，已保留候选。请增加不同来源的录像。"
    if min(after[k]["total"] for k in ("male", "female")) < 3:
        return False, "验证集需男女各至少 3 张，已保留候选。请补充不同来源的样本。"
    if not decreased:
        return False, "两类平均验证损失没有降低，继续使用原模型。"
    for key, name in (("male", "男"), ("female", "女")):
        if after[key]["wrong"] > before[key]["wrong"] or after[key]["recall"] < before[key]["recall"]:
            return False, f"验证集{name}类误判增加或召回率下降，继续使用原模型。"
    if after["balanced_recall"] <= before["balanced_recall"] and all(
            after[k]["wrong"] == before[k]["wrong"] for k in ("male", "female")):
        return False, "分类结果没有实质改善，继续使用原模型。"
    return True, "两类验证通过，已启用新模型。"
