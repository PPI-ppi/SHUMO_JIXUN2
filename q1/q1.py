"""
问题一：影响落点的关键因素分析
完整代码执行脚本（无绘图，严格对照建模文档）
所有输出文件保存到 q1 文件夹（该文件夹需已存在）

修改说明：
1. (1.1) 相关性分析增加"先筛相关"步骤：先计算Pearson r及其P值
   若 P≥0.05 且 |r|<0.1，直接判定为"无显著相关性"，不进行形态分类
2. 仅对存在显著相关性的变量对进行二次回归和形态判定
3. 无显著相关性的变量对，metric_name填"-"，metric_value填NaN
"""

import pandas as pd
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import numbers
from sklearn.impute import KNNImputer
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error
from scipy import stats
import shap
import warnings
warnings.filterwarnings('ignore')

# ================================================================
# 0. 配置
# ================================================================
DATA_FILE = '高尔夫球数据_清洗后_待插补.xlsx'
KNN_K = 5
RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = 20
XGB_N_ESTIMATORS = 200
XGB_MAX_DEPTH = 6
XGB_LEARNING_RATE = 0.1
RANDOM_STATE = 42
N_FOLDS = 5
OUTPUT_DIR = 'q1/'

# 相关性筛选阈值
PEARSON_P_THRESHOLD = 0.05
PEARSON_R_THRESHOLD = 0.1
ADJ_R2_DIFF_THRESHOLD = 0.05

# 小数精度格式化：将指定Excel文件中所有数值列设为6位小数
def _format_excel_precision(filepath):
    wb = load_workbook(filepath)
    ws = wb.active
    for row in ws.iter_rows(min_row=2, max_row=ws.max_row):
        for cell in row:
            if isinstance(cell.value, float):
                cell.number_format = '0.000000'
    wb.save(filepath)

# ================================================================
# 1. 数据读取
# ================================================================
df = pd.read_excel(DATA_FILE)

print("=" * 70)
print("【原始数据信息】")
print("=" * 70)
print(f"样本数: {len(df)}")
print(f"列名: {df.columns.tolist()}")
print(f"\n缺失值统计:\n{df.isnull().sum()}")
print("=" * 70)

# ================================================================
# 2. 定义输入X和输出Y
# ================================================================
X_cols = ['球速(mph)', '发射角(度)', '发射方向(度)', '自旋速率(rpm)', '自旋轴偏角(度)', '后旋(rpm)', '侧旋(rpm)', '杆头速度(mph)', '攻击角(度)']
Y_cols = ['飞行距离(yd)', '最高点高度(yd)', '横向偏移(yd)', '总距离(yd)']

X_raw = df[X_cols].copy()
Y_raw = df[Y_cols].copy()

# ================================================================
# 3. KNN全局插补（用于1.1）
# ================================================================
print("\n" + "=" * 70)
print("【步骤3】KNN全局插补（用于1.1），K = 5")
print("=" * 70)

df_full = pd.concat([X_raw, Y_raw], axis=1)
imputer_global = KNNImputer(n_neighbors=KNN_K, weights='uniform')
df_imputed_array = imputer_global.fit_transform(df_full)
df_imputed = pd.DataFrame(df_imputed_array, columns=df_full.columns)

df_imputed['发射角_平方'] = df_imputed['发射角(度)'] ** 2

print(f"插补后数据形状: {df_imputed.shape}")
print(f"插补后缺失值总数: {df_imputed.isnull().sum().sum()}")

df_imputed.to_excel(OUTPUT_DIR + '中间产物_1.1_全局插补完整数据.xlsx', index=False)
print("✅ 已保存: 中间产物_1.1_全局插补完整数据.xlsx")
print("=" * 70)

# ================================================================
# 4. (1.1) 相关性分析（含量化判定规则 + 先筛相关）
# ================================================================
print("\n" + "=" * 70)
print("【步骤4】(1.1) 相关性分析（先筛相关，再判形态）")
print("=" * 70)

X_11 = df_imputed[X_cols].copy()
Y_11 = df_imputed[Y_cols].copy()


def classify_relationship(u, v):
    """
    量化判定变量间关系形态
    流程：
    第一步：先筛相关
        - 计算Pearson r及其P值
        - 若 P >= 0.05 或 |r| < 0.1 → 判定为"无显著相关性"，直接返回
    第二步：形态判定（仅对存在显著相关性的变量对）
        1. 二次项显著(P<0.05) 且 二次adjR2 - 线性adjR2 > 0.05 → 非单调(抛物线型)
        2. 否则若 Fisher z检验 Spearman显著高于Pearson → 单调非线性
        3. 否则 → 线性
    """
    mask = ~(np.isnan(u) | np.isnan(v))
    u_clean, v_clean = u[mask], v[mask]
    n = len(u_clean)

    if n < 10:
        return {
            'relationship': '样本不足',
            'metric_name': np.nan,
            'metric_value': np.nan,
            'pearson_r': np.nan,
            'pearson_p': np.nan,
            'spearman_rho': np.nan,
            'adj_r2_quad': np.nan,
            'adj_r2_lin': np.nan,
            'p_value_quad': np.nan,
            '判定依据': '样本不足'
        }

    # ---- 第一步：先筛相关 ----
    pearson_r, pearson_p = stats.pearsonr(u_clean, v_clean)
    spearman_rho, _ = stats.spearmanr(u_clean, v_clean)

    # 若P>=0.05 或 |r|<0.1，判定为无显著相关性
    if pearson_p >= PEARSON_P_THRESHOLD or abs(pearson_r) < PEARSON_R_THRESHOLD:
        return {
            'relationship': '无显著相关性',
            'metric_name': '-',
            'metric_value': np.nan,
            'pearson_r': pearson_r,
            'pearson_p': pearson_p,
            'spearman_rho': spearman_rho,
            'adj_r2_quad': np.nan,
            'adj_r2_lin': np.nan,
            'p_value_quad': np.nan,
            '判定依据': f'Pearson P={pearson_p:.4f}≥{PEARSON_P_THRESHOLD} 或 |r|={abs(pearson_r):.4f}<{PEARSON_R_THRESHOLD}'
        }

    # ---- 第二步：形态判定（仅对显著相关的变量对） ----
    # 1. 线性回归
    X_lin = np.column_stack([np.ones(n), u_clean])
    beta_lin = np.linalg.lstsq(X_lin, v_clean, rcond=None)[0]
    y_pred_lin = X_lin @ beta_lin
    ss_res_lin = np.sum((v_clean - y_pred_lin) ** 2)
    ss_tot = np.sum((v_clean - np.mean(v_clean)) ** 2)
    r2_lin = 1 - ss_res_lin / ss_tot
    adj_r2_lin = 1 - (1 - r2_lin) * (n - 1) / (n - 2)

    # 2. 二次回归
    X_quad = np.column_stack([np.ones(n), u_clean, u_clean ** 2])
    beta_quad = np.linalg.lstsq(X_quad, v_clean, rcond=None)[0]
    y_pred_quad = X_quad @ beta_quad
    ss_res_quad = np.sum((v_clean - y_pred_quad) ** 2)
    r2_quad = 1 - ss_res_quad / ss_tot
    adj_r2_quad = 1 - (1 - r2_quad) * (n - 1) / (n - 3)

    # 3. 二次项显著性（t检验近似）
    se_quad = np.sqrt(np.sum((v_clean - y_pred_quad) ** 2) / (n - 3) /
                      np.sum((u_clean ** 2 - np.mean(u_clean ** 2)) ** 2))
    t_stat = beta_quad[2] / se_quad if se_quad > 0 else 0
    p_value_quad = 2 * (1 - stats.t.cdf(abs(t_stat), n - 3))

    # 4. Fisher z检验：Spearman vs Pearson
    z_r = np.arctanh(abs(pearson_r))
    z_rho = np.arctanh(abs(spearman_rho))
    se = np.sqrt(1/(n-3) + 1.03/(n-3))
    z_stat = (z_rho - z_r) / se if se > 0 else 0
    p_value_spearman = 2 * (1 - stats.norm.cdf(abs(z_stat)))

    # 5. 量化判定
    reason = ""

    if p_value_quad < 0.05 and (adj_r2_quad - adj_r2_lin) > ADJ_R2_DIFF_THRESHOLD:
        relationship = '非单调(抛物线型)'
        metric_value = adj_r2_quad
        metric_name = '二次AdjR²'
        reason = f"二次项P={p_value_quad:.4f}<0.05，且AdjR²差={adj_r2_quad - adj_r2_lin:.4f}>{ADJ_R2_DIFF_THRESHOLD}"

    elif p_value_spearman < 0.05:
        relationship = '单调非线性'
        metric_value = spearman_rho
        metric_name = 'Spearman ρ'
        reason = f"Fisher z检验P={p_value_spearman:.4f}<0.05，Spearman显著高于Pearson"

    else:
        relationship = '线性'
        metric_value = pearson_r
        metric_name = 'Pearson r'
        reason = f"Fisher z检验P={p_value_spearman:.4f}≥0.05，无非线性证据"

    return {
        'relationship': relationship,
        'metric_name': metric_name,
        'metric_value': metric_value,
        'pearson_r': pearson_r,
        'pearson_p': pearson_p,
        'spearman_rho': spearman_rho,
        'adj_r2_quad': adj_r2_quad,
        'adj_r2_lin': adj_r2_lin,
        'p_value_quad': p_value_quad,
        '判定依据': reason
    }


# 计算36对变量
print("正在计算36对变量组合的相关性...")
corr_results = {}
for x_col in X_cols:
    for y_col in Y_cols:
        corr_results[f"{x_col} vs {y_col}"] = classify_relationship(
            X_11[x_col].values, Y_11[y_col].values
        )
print("✅ 相关性计算完成")

# ================================================================
# 中间产物：相关性详细结果
# ================================================================
corr_detail_df = pd.DataFrame([
    {
        '输入参数': x_col,
        '输出参数': y_col,
        '关系形态': corr_results[f"{x_col} vs {y_col}"]['relationship'],
        '采用指标': corr_results[f"{x_col} vs {y_col}"]['metric_name'],
        '指标值': corr_results[f"{x_col} vs {y_col}"]['metric_value'],
        'Pearson_r': corr_results[f"{x_col} vs {y_col}"]['pearson_r'],
        'Pearson_P值': corr_results[f"{x_col} vs {y_col}"]['pearson_p'],
        'Spearman_rho': corr_results[f"{x_col} vs {y_col}"]['spearman_rho'],
        '线性AdjR²': corr_results[f"{x_col} vs {y_col}"]['adj_r2_lin'],
        '二次AdjR²': corr_results[f"{x_col} vs {y_col}"]['adj_r2_quad'],
        '二次项P值': corr_results[f"{x_col} vs {y_col}"]['p_value_quad'],
        '判定依据': corr_results[f"{x_col} vs {y_col}"]['判定依据']
    }
    for x_col in X_cols for y_col in Y_cols
])

corr_detail_df.to_excel(OUTPUT_DIR + '中间产物_1.1_相关性详细结果.xlsx', index=False)
print("✅ 已保存: 中间产物_1.1_相关性详细结果.xlsx")

# ================================================================
# 中间产物：(1.1)分组汇总表
# ================================================================
# 按输入参数分组，每个输出占一列
pivot_df = corr_detail_df.pivot(index='输入参数', columns='输出参数',
                                values=['关系形态', '采用指标', '指标值'])
pivot_df.to_excel(OUTPUT_DIR + '中间产物_1.1_分组汇总表.xlsx')
print("✅ 已保存: 中间产物_1.1_分组汇总表.xlsx")

# 打印(1.1)结果
print("\n" + "-" * 70)
print("【(1.1) 关联强度汇总表】")
print("-" * 70)
for x_col in X_cols:
    row = []
    for y_col in Y_cols:
        key = f"{x_col} vs {y_col}"
        res = corr_results[key]
        if res['metric_name'] == '-':
            row.append("无显著相关性")
        else:
            row.append(f"{res['metric_name']}={res['metric_value']:.4f}")
    print(f"{x_col:15s} | " + " | ".join(row))

print("\n" + "-" * 70)
print("【(1.1) 形态判定明细】")
print("-" * 70)
for x_col in X_cols:
    for y_col in Y_cols:
        key = f"{x_col} vs {y_col}"
        res = corr_results[key]
        print(f"{x_col:15s} vs {y_col:12s} → {res['relationship']:14s} | {res['判定依据']}")

# ================================================================
# 5. (1.2) 5折交叉验证 + 嵌套KNN插补 + 特征重要性
# ================================================================
print("\n" + "=" * 70)
print("【步骤5】(1.2) 5折交叉验证 + 嵌套KNN插补 + 特征重要性")
print("=" * 70)

X_12_raw = df[X_cols].copy()
y_12 = df['飞行距离(yd)'].copy()

kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)

rf_importances = []
xgb_importances = []
rf_shap_importances = []
xgb_shap_importances = []
rf_r2_scores = []
xgb_r2_scores = []
rf_rmse_scores = []
xgb_rmse_scores = []

fold = 1
for train_idx, val_idx in kf.split(X_12_raw):
    print(f"\n--- 第 {fold} 折 ---")

    X_train_raw = X_12_raw.iloc[train_idx].copy()
    X_val_raw = X_12_raw.iloc[val_idx].copy()
    y_train = y_12.iloc[train_idx].copy()
    y_val = y_12.iloc[val_idx].copy()

    # 嵌套插补：合并X和y联合插补
    train_full = pd.concat([X_train_raw, y_train], axis=1)
    imputer_fold = KNNImputer(n_neighbors=KNN_K, weights='uniform')
    train_imputed_array = imputer_fold.fit_transform(train_full)
    train_imputed = pd.DataFrame(train_imputed_array, columns=train_full.columns)

    val_full = pd.concat([X_val_raw, y_val], axis=1)
    val_imputed_array = imputer_fold.transform(val_full)
    val_imputed = pd.DataFrame(val_imputed_array, columns=val_full.columns)

    X_train = train_imputed[X_cols]
    y_train_imp = train_imputed['飞行距离(yd)']
    X_val = val_imputed[X_cols]
    y_val_imp = val_imputed['飞行距离(yd)']

    # ---- 随机森林 ----
    rf = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rf.fit(X_train, y_train_imp)
    rf_pred = rf.predict(X_val)
    rf_r2 = r2_score(y_val_imp, rf_pred)
    rf_rmse = np.sqrt(mean_squared_error(y_val_imp, rf_pred))
    rf_r2_scores.append(rf_r2)
    rf_rmse_scores.append(rf_rmse)
    rf_importances.append(rf.feature_importances_)

    # ---- 随机森林 SHAP ----
    rf_explainer = shap.TreeExplainer(rf)
    rf_shap_values = rf_explainer.shap_values(X_val)
    rf_shap_imp = np.abs(rf_shap_values).mean(axis=0)
    rf_shap_importances.append(rf_shap_imp)

    print(f"  随机森林: R²={rf_r2:.4f}, RMSE={rf_rmse:.2f} yd")

    # ---- XGBoost ----
    xgb_model = xgb.XGBRegressor(
        n_estimators=XGB_N_ESTIMATORS,
        max_depth=XGB_MAX_DEPTH,
        learning_rate=XGB_LEARNING_RATE,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    xgb_model.fit(X_train, y_train_imp)
    xgb_pred = xgb_model.predict(X_val)
    xgb_r2 = r2_score(y_val_imp, xgb_pred)
    xgb_rmse = np.sqrt(mean_squared_error(y_val_imp, xgb_pred))
    xgb_r2_scores.append(xgb_r2)
    xgb_rmse_scores.append(xgb_rmse)
    xgb_importances.append(xgb_model.feature_importances_)

    # ---- XGBoost SHAP ----
    xgb_explainer = shap.TreeExplainer(xgb_model)
    xgb_shap_values = xgb_explainer.shap_values(X_val)
    xgb_shap_imp = np.abs(xgb_shap_values).mean(axis=0)
    xgb_shap_importances.append(xgb_shap_imp)

    print(f"  XGBoost : R²={xgb_r2:.4f}, RMSE={xgb_rmse:.2f} yd")

    fold += 1

# ================================================================
# 中间产物：各折重要性得分矩阵
# ================================================================
rf_imp_df = pd.DataFrame(rf_importances, columns=X_cols)
rf_shap_df = pd.DataFrame(rf_shap_importances, columns=X_cols)
xgb_imp_df = pd.DataFrame(xgb_importances, columns=X_cols)
xgb_shap_df = pd.DataFrame(xgb_shap_importances, columns=X_cols)

with pd.ExcelWriter(OUTPUT_DIR + '中间产物_1.2_随机森林各折重要性.xlsx') as writer:
    rf_imp_df.to_excel(writer, sheet_name='feature_importances_', index=False)
    rf_shap_df.to_excel(writer, sheet_name='shap_importances_', index=False)

with pd.ExcelWriter(OUTPUT_DIR + '中间产物_1.2_XGBoost各折重要性.xlsx') as writer:
    xgb_imp_df.to_excel(writer, sheet_name='feature_importances_', index=False)
    xgb_shap_df.to_excel(writer, sheet_name='shap_importances_', index=False)
print("\n✅ 已保存: 中间产物_1.2_随机森林各折重要性.xlsx")
print("✅ 已保存: 中间产物_1.2_XGBoost各折重要性.xlsx")

# ================================================================
# 最终产物：特征重要性汇总（均值 ± 标准差）
# ================================================================
rf_mean = rf_imp_df.mean()
rf_std = rf_imp_df.std()
xgb_mean = xgb_imp_df.mean()
xgb_std = xgb_imp_df.std()
rf_shap_mean = rf_shap_df.mean()
rf_shap_std = rf_shap_df.std()
xgb_shap_mean = xgb_shap_df.mean()
xgb_shap_std = xgb_shap_df.std()

importance_summary = pd.DataFrame({
    '输入参数': X_cols,
    'RF_均值': rf_mean.values,
    'RF_标准差': rf_std.values,
    'XGB_均值': xgb_mean.values,
    'XGB_标准差': xgb_std.values,
    'RF_SHAP_均值': rf_shap_mean.values,
    'RF_SHAP_标准差': rf_shap_std.values,
    'XGB_SHAP_均值': xgb_shap_mean.values,
    'XGB_SHAP_标准差': xgb_shap_std.values
})

importance_summary['RF_排名'] = importance_summary['RF_均值'].rank(ascending=False).astype(int)
importance_summary['XGB_排名'] = importance_summary['XGB_均值'].rank(ascending=False).astype(int)
importance_summary['RF_SHAP_排名'] = importance_summary['RF_SHAP_均值'].rank(ascending=False).astype(int)
importance_summary['XGB_SHAP_排名'] = importance_summary['XGB_SHAP_均值'].rank(ascending=False).astype(int)
importance_summary['平均排名'] = (importance_summary['RF_排名'] + importance_summary['XGB_排名']
                                   + importance_summary['RF_SHAP_排名'] + importance_summary['XGB_SHAP_排名']) / 4
importance_summary['综合排名'] = importance_summary['平均排名'].rank(ascending=True).astype(int)
importance_summary['平均重要性'] = (importance_summary['RF_均值'] + importance_summary['XGB_均值']
                                    + importance_summary['RF_SHAP_均值'] + importance_summary['XGB_SHAP_均值']) / 4

importance_summary = importance_summary.sort_values('综合排名')

# 分类判定：根据数值分布自然断档划分（文档3.2.4）
imp_values = importance_summary['平均重要性'].values
gaps = []
for i in range(len(imp_values) - 1):
    gaps.append(imp_values[i] - imp_values[i + 1])

max_gap = max(gaps) if gaps else 0
if max_gap > 0.05:
    cutoff_idx = gaps.index(max_gap) + 1
    importance_summary['分类'] = '次要因素'
    importance_summary.iloc[:cutoff_idx, importance_summary.columns.get_loc('分类')] = '关键因素'
else:
    importance_summary['分类'] = '次要因素'
    importance_summary.iloc[:3, importance_summary.columns.get_loc('分类')] = '关键因素'

importance_summary.to_excel(OUTPUT_DIR + '最终产物_1.2_特征重要性汇总排名.xlsx', index=False)
_format_excel_precision(OUTPUT_DIR + '最终产物_1.2_特征重要性汇总排名.xlsx')
print("\n✅ 已保存: 最终产物_1.2_特征重要性汇总排名.xlsx")

# ================================================================
# 最终产物：模型预测性能
# ================================================================
performance_df = pd.DataFrame({
    '模型': ['随机森林', 'XGBoost'],
    '平均R²': [np.mean(rf_r2_scores), np.mean(xgb_r2_scores)],
    'R²标准差': [np.std(rf_r2_scores), np.std(xgb_r2_scores)],
    '平均RMSE_yd': [np.mean(rf_rmse_scores), np.mean(xgb_rmse_scores)],
    'RMSE标准差_yd': [np.std(rf_rmse_scores), np.std(xgb_rmse_scores)]
})
performance_df.to_excel(OUTPUT_DIR + '最终产物_1.2_模型预测性能.xlsx', index=False)
_format_excel_precision(OUTPUT_DIR + '最终产物_1.2_模型预测性能.xlsx')
print("✅ 已保存: 最终产物_1.2_模型预测性能.xlsx")

# ================================================================
# 打印最终结果
# ================================================================
print("\n" + "-" * 70)
print("【(1.2) 特征重要性汇总排名（均值 ± 标准差）】")
print("-" * 70)
for _, row in importance_summary.iterrows():
    print(f"{row['输入参数']:15s} | RF: {row['RF_均值']:.4f} ± {row['RF_标准差']:.4f} | "
          f"RF-SHAP: {row['RF_SHAP_均值']:.4f} ± {row['RF_SHAP_标准差']:.4f} | "
          f"XGB: {row['XGB_均值']:.4f} ± {row['XGB_标准差']:.4f} | "
          f"XGB-SHAP: {row['XGB_SHAP_均值']:.4f} ± {row['XGB_SHAP_标准差']:.4f} | "
          f"综合排名: {row['综合排名']} | {row['分类']}")

print("\n" + "-" * 70)
print("【(1.2) 最终分类】")
print("-" * 70)
print("关键因素:", importance_summary[importance_summary['分类'] == '关键因素']['输入参数'].tolist())
print("次要因素:", importance_summary[importance_summary['分类'] == '次要因素']['输入参数'].tolist())
print(f"分类依据: 数值分布断档划分（最大gap={max_gap:.4f}）")

print("\n" + "-" * 70)
print("【随机森林与XGBoost预测性能（5折交叉验证）】")
print("-" * 70)
print(f"随机森林: R² = {np.mean(rf_r2_scores):.4f} ± {np.std(rf_r2_scores):.4f}, "
      f"RMSE = {np.mean(rf_rmse_scores):.2f} ± {np.std(rf_rmse_scores):.2f} yd")
print(f"XGBoost : R² = {np.mean(xgb_r2_scores):.4f} ± {np.std(xgb_r2_scores):.4f}, "
      f"RMSE = {np.mean(xgb_rmse_scores):.2f} ± {np.std(xgb_rmse_scores):.2f} yd")

# ================================================================
# 执行完成总结
# ================================================================
print("\n" + "=" * 70)
print("【问题一代码执行完成】")
print("=" * 70)
print("\n📁 中间产物清单（保存在 q1 文件夹下）:")
print("  1. 中间产物_1.1_全局插补完整数据.xlsx")
print("  2. 中间产物_1.1_相关性详细结果.xlsx")
print("  3. 中间产物_1.1_分组汇总表.xlsx")
print("  4. 中间产物_1.2_随机森林各折重要性.xlsx（含两个sheet: feature_importances_ / shap_importances_）")
print("  5. 中间产物_1.2_XGBoost各折重要性.xlsx（含两个sheet: feature_importances_ / shap_importances_）")
print("\n📁 最终产物清单（保存在 q1 文件夹下）:")
print("  6. 最终产物_1.2_特征重要性汇总排名.xlsx")
print("  7. 最终产物_1.2_模型预测性能.xlsx")
print("=" * 70)
print("\n✅ 问题一全部代码执行完毕！")