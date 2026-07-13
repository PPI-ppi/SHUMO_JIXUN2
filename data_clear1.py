import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# ==========================================
# 1. 读取数据 & 初始去重
# ==========================================
file_path = "附件（实训题2）.xlsx"
df = pd.read_excel(file_path, sheet_name="高尔夫球实测数据", header=2)

print("="*50)
print("STEP 0: 数据加载")
print(f"原始数据形状: {df.shape}")

# 将“序号”设为索引（便于追踪），并从数据列中移除
if '序号' in df.columns:
    df.set_index('序号', inplace=True)

# 删除所有字段完全相同的重复行（保留第一条）
initial_rows = df.shape[0]
df.drop_duplicates(keep='first', inplace=True)
print(f"删除重复记录: {initial_rows - df.shape[0]} 行")
print(f"当前数据形状: {df.shape}")

# 保存原始数据快照（用于后续辅助判断，不受清洗修改影响）
df_original = df.copy()

# ==========================================
# 2. 硬约束校验：自旋速率的勾股定理一致性
# ==========================================
print("\n" + "="*50)
print("STEP 1: 自旋速率物理一致性校验（勾股定理）")

def check_spin_consistency(df, tolerance=5.0):
    """
    检查 自旋速率 是否等于 sqrt(后旋^2 + 侧旋^2)
    若不匹配，说明总转速数据不可信，将其置为 NaN
    """
    # 找出三列都没有缺失的行（只校验这些行）
    mask_valid = df[['自旋速率(rpm)', '后旋(rpm)', '侧旋(rpm)']].notna().all(axis=1)
    
    if mask_valid.sum() == 0:
        print("  警告：没有完整的三列数据可供校验")
        return df
    
    # 计算理论值
    theoretical = np.sqrt(df.loc[mask_valid, '后旋(rpm)']**2 + df.loc[mask_valid, '侧旋(rpm)']**2)
    actual = df.loc[mask_valid, '自旋速率(rpm)']
    
    # 找出误差超标的行
    diff = np.abs(actual - theoretical)
    inconsistent_idx = diff[diff > tolerance].index
    
    if len(inconsistent_idx) > 0:
        df.loc[inconsistent_idx, '自旋速率(rpm)'] = np.nan
        print(f"  ⚡ 发现 {len(inconsistent_idx)} 行总自旋速率与分力不匹配，已将其置为 NaN")
        # 展示前3个误差最大的示例
        sample_diffs = diff.loc[inconsistent_idx].sort_values(ascending=False).head(3)
        for idx, err in sample_diffs.items():
            print(f"    序号 {idx}，误差 {err:.2f} rpm")
    else:
        print("  ✅ 所有数据均满足勾股定理，一致性校验通过")
    
    return df

df = check_spin_consistency(df, tolerance=5.0)

# ==========================================
# 3. 单变量稳健离群检测（MAD - 中位数绝对偏差）
# ==========================================
print("\n" + "="*50)
print("STEP 2: 单变量 MAD 离群检测（检测极端记录值）")

def mad_outlier_detection(df, columns, threshold=3.5):
    """
    基于中位数绝对偏差(MAD)检测单变量极端值
    阈值 3.5 在正态假设下对应 p<0.0005，非常严格
    """
    total_outliers = 0
    for col in columns:
        if col not in df.columns:
            continue
        
        # 忽略已有的 NaN
        data = df[col].dropna()
        if len(data) == 0:
            continue
        
        median = np.median(data)
        mad = np.median(np.abs(data - median))
        
        # 如果数据完全一致（标准差为0），则跳过
        if mad == 0:
            continue
        
        # 计算稳健 Z-score
        mod_z = 0.6745 * (data - median) / mad
        outlier_mask = np.abs(mod_z) > threshold
        outlier_indices = data[outlier_mask].index
        
        if len(outlier_indices) > 0:
            df.loc[outlier_indices, col] = np.nan
            total_outliers += len(outlier_indices)
            print(f"  列 '{col}' 发现 {len(outlier_indices)} 个极端离群点，已转为 NaN")
    
    if total_outliers == 0:
        print("  ✅ 所有数值列未发现极端单变量离群点")
    return df

# 获取所有数值列（排除已经过校验的“自旋速率”，但也可以再跑一遍）
# 注意：攻击角分布严重偏态，交给 STEP 2.5 的 IQR 方法专门处理，此处排除
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if '攻击角(度)' in numeric_cols:
    numeric_cols.remove('攻击角(度)')
df = mad_outlier_detection(df, numeric_cols, threshold=4.0)

# ==========================================
# 2.5 攻击角特殊处理（分布严重偏态，改用IQR方法）
# ==========================================
print("\n" + "="*50)
print("STEP 2.5: 攻击角 IQR 离群检测（分布偏态，改用分位数法）")

data_attack = df['攻击角(度)'].dropna()
if len(data_attack) > 0:
    Q1 = data_attack.quantile(0.25)
    Q3 = data_attack.quantile(0.75)
    iqr = Q3 - Q1
    lower_iqr = Q1 - 3 * iqr
    upper_iqr = Q3 + 3 * iqr
    outlier_mask_iqr = (data_attack < lower_iqr) | (data_attack > upper_iqr)
    outlier_indices_iqr = data_attack[outlier_mask_iqr].index

    if len(outlier_indices_iqr) > 0:
        df.loc[outlier_indices_iqr, '攻击角(度)'] = np.nan
        print(f"  IQR 检测发现 {len(outlier_indices_iqr)} 个攻击角极端值，已转为 NaN")
        for idx in outlier_indices_iqr:
            print(f"    序号 {idx}，攻击角={data_attack.loc[idx]:.2f}°（正常范围 [{lower_iqr:.2f}, {upper_iqr:.2f}]）")
    else:
        print("  ✅ 攻击角未发现IQR极端值")
else:
    print("  跳过：攻击角无有效数据")

# ==========================================
# 2.6 杆头速度异常连带处理（传感器部分失效）
# ==========================================
print("\n" + "="*50)
print("STEP 2.6: 杆头速度传感器异常连带处理")

# 原始数据中杆头速度为0但球速>0，说明传感器部分失效
hs_zero_mask = (df_original['杆头速度(mph)'] == 0) & (df_original['球速(mph)'] > 0)
if hs_zero_mask.any():
    hs_zero_indices = df_original[hs_zero_mask].index
    # 这些行的攻击角至今未被标记为NaN的，也置为NaN
    attack_not_na_mask = df.loc[hs_zero_indices, '攻击角(度)'].notna()
    if attack_not_na_mask.any():
        df.loc[attack_not_na_mask[attack_not_na_mask].index, '攻击角(度)'] = np.nan
        print(f"  ⚡ 发现 {attack_not_na_mask.sum()} 行杆头速度为0，对应攻击角也置为 NaN")
    else:
        print("  杆头速度为0的行，攻击角已被其他步骤处理")
else:
    print("  未发现杆头速度为0的异常行")

# ==========================================
# 2.7 Smash Factor（击球效率）一致性校验
# ==========================================
print("\n" + "="*50)
print("STEP 2.7: 击球效率 Smash Factor 一致性校验（球速/杆头速度 > 1.5 为物理不可能）")

sf_valid = df[['球速(mph)', '杆头速度(mph)']].notna().all(axis=1)
if sf_valid.any():
    sf = df.loc[sf_valid, '球速(mph)'] / df.loc[sf_valid, '杆头速度(mph)']

    # SF > 1.5：物理不可能，无法判断是球速偏高还是杆速偏低，两列都置NaN
    too_high = sf[sf > 1.5]
    if len(too_high) > 0:
        df.loc[too_high.index, ['球速(mph)', '杆头速度(mph)']] = np.nan
        print(f"  ⚡ 发现 {len(too_high)} 行 Smash Factor > 1.5（物理不可能），球速和杆头速度已置为 NaN")
        for idx in too_high.index:
            orig_bs = df_original.loc[idx, '球速(mph)']
            orig_hs = df_original.loc[idx, '杆头速度(mph)']
            print(f"    序号 {idx}：球速={orig_bs:.1f}, 杆头速度={orig_hs:.1f}, SF={sf.loc[idx]:.2f}")

    # SF < 1.0：能量传递极度异常，同样标记
    too_low = sf[sf < 1.0]
    if len(too_low) > 0:
        df.loc[too_low.index, ['球速(mph)', '杆头速度(mph)']] = np.nan
        print(f"  ⚡ 发现 {len(too_low)} 行 Smash Factor < 1.0（能量传递异常），已置为 NaN")
        for idx in too_low.index:
            print(f"    序号 {idx}：球速={df_original.loc[idx, '球速(mph)']:.1f}, 杆头速度={df_original.loc[idx, '杆头速度(mph)']:.1f}, SF={too_low.loc[idx]:.2f}")

    if len(too_high) == 0 and len(too_low) == 0:
        print("  ✅ 所有 Smash Factor 在合理范围内")

    # SF 在 1.0~1.2 之间的行（可能是失误击球，仅供报告，不做标记）
    low_but_possible = sf[(sf >= 1.0) & (sf < 1.2)]
    if len(low_but_possible) > 0:
        print(f"  信息：{len(low_but_possible)} 行 SF 在 1.0~1.2 之间（可能为失误击球，未做处理）")
else:
    print("  跳过：无同时具备有效球速和杆头速度的样本")

# ==========================================
# 4. 多变量物理关系残差检测（揪出组合逻辑矛盾）
# ==========================================
print("\n" + "="*50)
print("STEP 3: 多变量物理残差检测（检测变量组合违背物理定律）")

# 物理特征映射（根据高尔夫球空气动力学设定）
# 这里按照你确认的升级版，加入了“攻击角”
physical_mapping = {
    # 纵向弹道：球速给能量，发射角定抛物线，后旋给升力，攻击角修正起飞效率
    '飞行距离(yd)': ['球速(mph)', '发射角(度)', '后旋(rpm)', '攻击角(度)'],
    '最高点高度(yd)': ['球速(mph)', '发射角(度)', '后旋(rpm)', '攻击角(度)'],
    '总距离(yd)': ['球速(mph)', '发射角(度)', '后旋(rpm)', '攻击角(度)'],
    # 水平弯曲：方向、侧旋决定偏移方向，球速放大偏移幅度
    '横向偏移(yd)': ['发射方向(度)', '侧旋(rpm)', '球速(mph)']
}

def residual_check(df, feature_list, target_col, threshold=4.0, degree=2):
    """
    用多项式回归拟合物理规律，将残差超过 threshold 倍 MAD 的点标记为异常
    degree=2 可捕捉球速-距离的非线性关系及特征交互效应
    """
    # 剔除参与回归的特征和目标列中有缺失的行（只用于训练）
    sub_df = df[feature_list + [target_col]].dropna()

    # 如果有效样本太少，跳过检测
    if len(sub_df) < 30:
        print(f"  跳过 {target_col}：有效样本不足 30 个")
        return df

    X = sub_df[feature_list].values
    y = sub_df[target_col].values

    # 多项式特征扩展（含交互项），以捕捉非线性物理关系
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    X_poly = poly.fit_transform(X)

    # 标准化：多项式特征尺度差异大（如 球速^2 与 发射角^2 量级不同）
    scaler = StandardScaler()
    X_poly_scaled = scaler.fit_transform(X_poly)

    # 训练多项式回归
    model = LinearRegression()
    model.fit(X_poly_scaled, y)
    y_pred = model.predict(X_poly_scaled)
    residuals = y - y_pred

    # 计算残差的稳健阈值（用 MAD 防止极端残差影响）
    median_res = np.median(residuals)
    mad_res = np.median(np.abs(residuals - median_res))
    sigma = 1.4826 * mad_res

    # 如果残差完全一致（sigma=0），则无需检测
    if sigma == 0:
        print(f"  跳过 {target_col}：残差无波动")
        return df

    upper = median_res + threshold * sigma
    lower = median_res - threshold * sigma

    # 找出异常行（在 sub_df 的索引范围内）
    outlier_indices = []
    for idx in sub_df.index:
        # 用多项式回归模型预测该样本（需做相同的变换和标准化）
        x_sample = df.loc[idx, feature_list].values.reshape(1, -1)
        x_poly = poly.transform(x_sample)
        x_scaled = scaler.transform(x_poly)
        pred = model.predict(x_scaled)[0]
        actual = df.loc[idx, target_col]
        res = actual - pred
        if res > upper or res < lower:
            outlier_indices.append(idx)

    if len(outlier_indices) > 0:
        df.loc[outlier_indices, target_col] = np.nan
        print(f"  目标 '{target_col}'：发现 {len(outlier_indices)} 个物理组合异常（实际值严重偏离多项式回归预测），已转为 NaN")
    else:
        print(f"  目标 '{target_col}'：未发现物理组合异常")

    return df

# 遍历执行残差检测
for target, features in physical_mapping.items():
    if target not in df.columns:
        continue
    # 检查特征列是否都存在
    exist_features = [f for f in features if f in df.columns]
    if len(exist_features) == len(features):
        df = residual_check(df, exist_features, target, threshold=4.0)
    else:
        missing = set(features) - set(exist_features)
        print(f"  跳过 {target}：缺少特征 {missing}")

# ==========================================
# 5. 输出清洗后的数据（供下一步 KNN 插补使用）
# ==========================================
print("\n" + "="*50)
print("STEP 4: 清洗完成，输出中间数据集")

total_missing = df.isnull().sum().sum()
print(f"当前数据形状: {df.shape}")
print("各列缺失值数量（含原始缺失 + 新标记异常）：")
print(df.isnull().sum()[df.isnull().sum() > 0])  # 只显示有缺失的列
print(f"\n总缺失值个数: {total_missing}")

# 保存为 Excel 文件，供下一步 KNN 使用
output_file = "高尔夫球数据_清洗后_待插补.xlsx"
df.to_excel(output_file)
print(f"\n✅ 清洗后的数据已保存为: {output_file}")