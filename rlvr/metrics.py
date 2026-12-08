"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _name(value):
    return isinstance(value, str) and bool(value)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if not all(type(value) is int for value in (n, c, k)) or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("invalid sample counts or k")
    if n - c < k:
        return 1.0
    return float(1 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if (not all(isinstance(value, dict) for value in (a, b, families)) or
            not a or a.keys() != b.keys() or a.keys() != families.keys() or
            any(not _name(key) for key in a) or
            any(not _finite(value) for value in (*a.values(), *b.values())) or
            any(not _name(value) for value in families.values()) or
            type(iters) is not int or iters <= 0 or type(seed) is not int):
        raise ValueError("invalid paired bootstrap inputs")
    groups = defaultdict(list)
    for key in sorted(a):
        groups[families[key]].append(a[key] - b[key])
    strata = [groups[family] for family in sorted(groups)]
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        total = sum(group[rng.randrange(len(group))] for group in strata for _ in range(len(group)))
        means.append(total / len(a))
    means.sort()
    point = sum(a[key] - b[key] for key in sorted(a)) / len(a)
    return (float(point), float(means[math.ceil(0.025 * iters) - 1]),
            float(means[math.ceil(0.975 * iters) - 1]))


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if (not isinstance(rows, list) or not isinstance(k_list, (list, tuple)) or
            any(type(k) is not int or k <= 0 for k in k_list) or len(set(k_list)) != len(k_list)):
        raise ValueError("invalid rows or k_list")
    pairs = defaultdict(list)
    seen = set()
    for row in rows:
        if (not isinstance(row, dict) or
                any(not _name(row.get(key)) for key in ("checkpoint", "family", "id")) or
                any(type(row.get(key)) is not bool for key in ("greedy", "formatted", "truncated")) or
                type(row.get("correct")) is not int or row["correct"] not in (0, 1) or
                any(type(row.get(key)) is not int or row[key] < 0 for key in ("sample_idx", "length"))):
            raise ValueError("invalid scored completion")
        key = (row["checkpoint"], row["id"])
        sample = (*key, row["sample_idx"])
        if sample in seen:
            raise ValueError("duplicate sample index")
        seen.add(sample)
        pairs[key].append(row)
    for group in pairs.values():
        sampled = [row for row in group if not row["greedy"]]
        if (len({row["family"] for row in group}) != 1 or
                sum(row["greedy"] for row in group) != 1 or not sampled or
                any(k > len(sampled) for k in k_list)):
            raise ValueError("each task needs one family, one greedy, and enough sampled completions")

    def summarize_groups(groups):
        all_rows = [row for group in groups for row in group]
        result = {}
        for k in k_list:
            values = []
            for group in groups:
                sampled = [row for row in group if not row["greedy"]]
                values.append(pass_at_k(len(sampled), sum(row["correct"] for row in sampled), k))
            result[f"pass_at_{k}"] = sum(values) / len(values)
        result["greedy_accuracy"] = sum(row["correct"] for row in all_rows if row["greedy"]) / len(groups)
        for output, field in (("format_rate", "formatted"), ("truncation_rate", "truncated"),
                              ("mean_length", "length")):
            result[output] = sum(row[field] for row in all_rows) / len(all_rows)
        return result

    by_checkpoint = defaultdict(list)
    for (checkpoint, _), group in sorted(pairs.items()):
        by_checkpoint[checkpoint].append(group)
    result = {}
    for checkpoint in sorted(by_checkpoint):
        groups = by_checkpoint[checkpoint]
        by_family = defaultdict(list)
        for group in groups:
            by_family[group[0]["family"]].append(group)
        result[checkpoint] = summarize_groups(groups)
        result[checkpoint]["by_family"] = {
            family: summarize_groups(by_family[family]) for family in sorted(by_family)}
    return result
