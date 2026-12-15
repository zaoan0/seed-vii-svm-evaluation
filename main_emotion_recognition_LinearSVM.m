function main_emotion_recognition_LinearSVM()
    % SEED-VII六分类情绪识别 - 线性SVM完整版
    % 
    % 功能: 基于线性SVM的情绪识别系统
    % 数据集: SEED-VII (六分类)
    % 划分方式: 随机划分样本（70%训练/30%测试）
    % 
    % 版本: v1.0
    % 日期: 2025-12-24

    clc; clear; close all;

    fprintf('╔════════════════════════════════════════════════════╗\n');
    fprintf('║     SEED-VII 六分类情绪识别系统                   ║\n');
    fprintf('║     分类器: 线性SVM                                ║\n');
    fprintf('║     版本: v1.0                                     ║\n');
    fprintf('╚════════════════════════════════════════════════════╝\n\n');

    %% ========== 参数配置 ==========
    params = struct();
    params.data_dir = getenv('SEED_VII_DATA');
    if isempty(params.data_dir), error('Set SEED_VII_DATA to the local feature folder.'); end
    params.n_subjects = 20;
    params.train_ratio = 0.7;
    params.random_seed = 42;  % 随机种子，保证可复现

    fprintf('配置参数:\n');
    fprintf('  数据目录: %s\n', params.data_dir);
    fprintf('  受试者数: %d\n', params.n_subjects);
    fprintf('  训练比例: %.0f%%\n', params.train_ratio * 100);
    fprintf('  随机种子: %d\n', params.random_seed);
    fprintf('\n');

    %% ========== 步骤1: 数据加载 ==========
    fprintf('════════════════════════════════════════════════════\n');
    fprintf('步骤 1/10: 数据加载\n');
    fprintf('════════════════════════════════════════════════════\n\n');

    all_features = [];
    all_labels = [];
    load_success = 0;
    load_failed = 0;

    fprintf('加载受试者数据:\n');
    for subj = 1:params.n_subjects
        data_path = fullfile(params.data_dir, sprintf('%d.mat', subj));

        if ~exist(data_path, 'file')
            fprintf('  [%02d/%02d] ✗ 受试者%d: 文件不存在\n', subj, params.n_subjects, subj);
            load_failed = load_failed + 1;
            continue;
        end

        fprintf('  [%02d/%02d] 加载受试者%d...', subj, params.n_subjects, subj);

        try
            [features, labels, ~] = loadSEEDVIIData(data_path);
            all_features = [all_features; features];
            all_labels = [all_labels; labels];
            load_success = load_success + 1;
            fprintf(' ✓ (%d样本)\n', size(features, 1));
        catch ME
            fprintf(' ✗ 错误: %s\n', ME.message);
            load_failed = load_failed + 1;
        end
    end

    fprintf('\n加载统计:\n');
    fprintf('  成功: %d个受试者\n', load_success);
    fprintf('  失败: %d个受试者\n', load_failed);
    fprintf('  总数据: %d样本 × %d特征\n', size(all_features, 1), size(all_features, 2));

    if load_success == 0
        error('错误: 没有成功加载任何数据！请检查数据路径。');
    end

    %% ========== 步骤2: 过滤中性情绪 ==========
    fprintf('\n════════════════════════════════════════════════════\n');
    fprintf('步骤 2/10: 过滤中性情绪\n');
    fprintf('════════════════════════════════════════════════════\n\n');

    original_count = length(all_labels);
    valid_idx = all_labels > 0;
    all_features = all_features(valid_idx, :);
    all_labels = all_labels(valid_idx);
    neutral_count = original_count - length(all_labels);

    fprintf('过滤结果:\n');
    fprintf('  原始样本: %d\n', original_count);
    fprintf('  中性样本: %d (%.1f%%)\n', neutral_count, 100*neutral_count/original_count);
    fprintf('  保留样本: %d (%.1f%%)\n', length(all_labels), 100*length(all_labels)/original_count);

    % 显示六类情绪分布
    fprintf('\n六类情绪分布:\n');
    emotions = {'快乐', '悲伤', '恐惧', '厌恶', '惊讶', '愤怒'};
    fprintf('  %-8s  %-10s  %-10s\n', '情绪', '样本数', '占比');
    fprintf('  %s\n', repmat('-', 1, 35));

    for i = 1:6
        count = sum(all_labels == i);
        fprintf('  %-8s  %10d  %9.1f%%\n', emotions{i}, count, 100*count/length(all_labels));
    end

    %% ========== 步骤3: 数据质量检查 ==========
    fprintf('\n════════════════════════════════════════════════════\n');
    fprintf('步骤 3/10: 数据质量检查\n');
    fprintf('════════════════════════════════════════════════════\n\n');

    % 检查异常值
    nan_count = sum(isnan(all_features(:)));
    inf_count = sum(isinf(all_features(:)));
    total_elements = numel(all_features);

    fprintf('数据质量检查:\n');
    fprintf('  总元素数: %d\n', total_elements);
    fprintf('  NaN数量: %d (%.4f%%)\n', nan_count, 100*nan_count/total_elements);
    fprintf('  Inf数量: %d (%.4f%%)\n', inf_count, 100*inf_count/total_elements);

    if nan_count > 0 || inf_count > 0
        fprintf('\n  ⚠ 检测到异常值，正在处理...\n');
        all_features(isnan(all_features)) = 0;
        all_features(isinf(all_features)) = 0;
        fprintf('  ✓ 异常值已替换为0\n');
    else
        fprintf('  ✓ 数据质量良好，无异常值\n');
    end

    % 显示特征统计
    fprintf('\n特征统计:\n');
    fprintf('  均值范围: [%.4f, %.4f]\n', min(mean(all_features)), max(mean(all_features)));
    fprintf('  标准差范围: [%.4f, %.4f]\n', min(std(all_features)), max(std(all_features)));
    fprintf('  最小值: %.4f\n', min(all_features(:)));
    fprintf('  最大值: %.4f\n', max(all_features(:)));

    %% ========== 步骤4: 数据划分 ==========
    fprintf('\n════════════════════════════════════════════════════\n');
    fprintf('步骤 4/10: 训练/测试集划分\n');
    fprintf('════════════════════════════════════════════════════\n\n');

    % 设置随机种子确保可复现
    rng(params.random_seed);

    % 分层划分（保持类别比例）
    cv = cvpartition(all_labels, 'HoldOut', 1 - params.train_ratio);

    train_idx = training(cv);
    test_idx = test(cv);

    train_features = all_features(train_idx, :);
    train_labels = all_labels(train_idx);
    test_features = all_features(test_idx, :);
    test_labels = all_labels(test_idx);

    fprintf('划分方式: 分层随机划分\n');
    fprintf('  训练集: %d样本 (%.1f%%)\n', length(train_labels), 100*params.train_ratio);
    fprintf('  测试集: %d样本 (%.1f%%)\n', length(test_labels), 100*(1-params.train_ratio));

    % 显示训练集和测试集的类别分布
    fprintf('\n训练集类别分布:\n');
    for i = 1:6
        train_count = sum(train_labels == i);
        test_count = sum(test_labels == i);
        fprintf('  %s: 训练%d, 测试%d\n', emotions{i}, train_count, test_count);
    end

    %% ========== 步骤5: 特征归一化 ==========
    fprintf('\n════════════════════════════════════════════════════\n');
    fprintf('步骤 5/10: 特征归一化 (Z-score)\n');
    fprintf('════════════════════════════════════════════════════\n\n');

    fprintf('使用训练集计算归一化参数...\n');
    [train_features_norm, mu, sigma] = normalizeFeatures(train_features);

    fprintf('应用到测试集...\n');
    test_features_norm = (test_features - mu) ./ sigma;

    % 处理归一化后的异常值
    test_features_norm(isnan(test_features_norm)) = 0;
    test_features_norm(isinf(test_features_norm)) = 0;

    fprintf('\n归一化完成:\n');
    fprintf('  训练集: 均值=%.4f, 标准差=%.4f\n', ...
        mean(train_features_norm(:)), std(train_features_norm(:)));
    fprintf('  测试集: 均值=%.4f, 标准差=%.4f\n', ...
        mean(test_features_norm(:)), std(test_features_norm(:)));

    %% ========== 步骤6: 训练线性SVM ==========
    fprintf('\n════════════════════════════════════════════════════\n');
    fprintf('步骤 6/10: 训练线性SVM分类器\n');
    fprintf('════════════════════════════════════════════════════\n\n');

    tic;
    model = trainLinearSVM(train_features_norm, train_labels);
    total_train_time = toc;

    fprintf('\n训练完成！总耗时: %.2f秒\n', total_train_time);

    %% ========== 步骤7: 训练集评估 ==========
    fprintf('\n════════════════════════════════════════════════════\n');
    fprintf('步骤 7/10: 训练集性能评估\n');
    fprintf('════════════════════════════════════════════════════\n\n');

    [train_acc, train_cm, ~, train_metrics] = evaluateModel(model, train_features_norm, train_labels);

    fprintf('\n训练集性能摘要:\n');
    fprintf('  总体准确率: %.2f%%\n', train_acc * 100);
    fprintf('  宏平均F1: %.3f\n', train_metrics.macro_f1);
    fprintf('  宏平均精确率: %.3f\n', mean(train_metrics.precision));
    fprintf('  宏平均召回率: %.3f\n', mean(train_metrics.recall));

    %% ========== 步骤8: 测试集评估 ==========
    fprintf('\n════════════════════════════════════════════════════\n');
    fprintf('步骤 8/10: 测试集性能评估\n');
    fprintf('════════════════════════════════════════════════════\n\n');

    [test_acc, test_cm, pred_labels, test_metrics] = evaluateModel(model, test_features_norm, test_labels);

    fprintf('\n测试集性能摘要:\n');
    fprintf('  总体准确率: %.2f%%\n', test_acc * 100);
    fprintf('  宏平均F1: %.3f\n', test_metrics.macro_f1);
    fprintf('  宏平均精确率: %.3f\n', mean(test_metrics.precision));
    fprintf('  宏平均召回率: %.3f\n', mean(test_metrics.recall));

    %% ========== 步骤9: 结果可视化 ==========
    fprintf('\n════════════════════════════════════════════════════\n');
    fprintf('步骤 9/10: 结果可视化\n');
    fprintf('════════════════════════════════════════════════════\n\n');

    visualizeResults(test_cm, test_labels, pred_labels, test_metrics);
    fprintf('✓ 可视化结果已保存: seedvii_results.png\n');

    %% ========== 步骤10: 保存结果 ==========
    fprintf('\n════════════════════════════════════════════════════\n');
    fprintf('步骤 10/10: 保存结果\n');
    fprintf('════════════════════════════════════════════════════\n\n');

    % 构建结果结构体
    results = struct();
    results.model = model;
    results.params = params;
    results.data_info = struct(...
        'total_samples', length(all_labels), ...
        'train_samples', length(train_labels), ...
        'test_samples', length(test_labels), ...
        'n_features', size(all_features, 2), ...
        'n_classes', 6);
    results.train_acc = train_acc;
    results.test_acc = test_acc;
    results.train_cm = train_cm;
    results.test_cm = test_cm;
    results.train_metrics = train_metrics;
    results.test_metrics = test_metrics;
    results.normalization = struct('mu', mu, 'sigma', sigma);
    results.classifier = 'LinearSVM';
    results.split_method = 'random_stratified';
    results.timestamp = datetime('now');
    results.train_time = total_train_time;

    % 保存
    save('seedvii_results_LinearSVM.mat', 'results');
    fprintf('✓ 完整结果已保存: seedvii_results_LinearSVM.mat\n');

    %% ========== 最终报告 ==========
    fprintf('\n');
    fprintf('╔════════════════════════════════════════════════════╗\n');
    fprintf('║              系统运行完成！                        ║\n');
    fprintf('╚════════════════════════════════════════════════════╝\n');
    fprintf('\n');
    fprintf('═══════════════════ 配置信息 ═══════════════════\n');
    fprintf('  分类器: 线性SVM (One-vs-All)\n');
    fprintf('  核函数: 线性核\n');
    fprintf('  数据划分: 随机分层划分\n');
    fprintf('  训练/测试: %.0f%%/%.0f%%\n', params.train_ratio*100, (1-params.train_ratio)*100);
    fprintf('\n');
    fprintf('═══════════════════ 数据统计 ═══════════════════\n');
    fprintf('  受试者数: %d (成功加载%d个)\n', params.n_subjects, load_success);
    fprintf('  总样本数: %d\n', length(all_labels));
    fprintf('  训练样本: %d (%.1f%%)\n', length(train_labels), 100*length(train_labels)/length(all_labels));
    fprintf('  测试样本: %d (%.1f%%)\n', length(test_labels), 100*length(test_labels)/length(all_labels));
    fprintf('  特征维度: %d\n', size(all_features, 2));
    fprintf('  类别数: 6\n');
    fprintf('\n');
    fprintf('═══════════════════ 性能指标 ═══════════════════\n');
    fprintf('  训练准确率: %.2f%%\n', train_acc * 100);
    fprintf('  测试准确率: %.2f%% ⭐\n', test_acc * 100);
    fprintf('  训练F1分数: %.3f\n', train_metrics.macro_f1);
    fprintf('  测试F1分数: %.3f\n', test_metrics.macro_f1);
    fprintf('\n');
    fprintf('═══════════════════ 计算时间 ═══════════════════\n');
    fprintf('  模型训练: %.2f秒\n', total_train_time);
    fprintf('\n');
    fprintf('═══════════════════ 性能分析 ═══════════════════\n');

    % 性能评级
    if test_acc > 0.80
        rating = '优秀 ✓✓✓';
        comment = '准确率超过80%%，性能优秀！';
    elseif test_acc > 0.70
        rating = '良好 ✓✓';
        comment = '准确率70-80%%，性能良好';
    elseif test_acc > 0.60
        rating = '中等 ✓';
        comment = '准确率60-70%%，性能中等';
    elseif test_acc > 0.50
        rating = '基线 ○';
        comment = '准确率50-60%%，达到基线水平';
    else
        rating = '需改进 △';
        comment = '准确率低于50%%，建议改进';
    end

    fprintf('  性能评级: %s\n', rating);
    fprintf('  评价: %s\n', comment);

    % 过拟合检查
    overfit_gap = train_acc - test_acc;
    fprintf('\n  过拟合检查:\n');
    fprintf('    训练-测试差距: %.2f%%\n', overfit_gap * 100);
    if overfit_gap < 0.05
        fprintf('    ✓ 无过拟合风险\n');
    elseif overfit_gap < 0.15
        fprintf('    ○ 轻微过拟合\n');
    else
        fprintf('    ⚠ 可能存在过拟合\n');
    end

    fprintf('\n');
    fprintf('═══════════════════ 注意事项 ═══════════════════\n');
    fprintf('  ⚠ 当前使用随机样本划分，存在轻微数据泄露风险\n');
    fprintf('  ℹ 如需严格评估，建议使用按受试者划分\n');
    fprintf('  ℹ 线性SVM训练快速，适合大规模数据\n');
    fprintf('  ℹ 结果已保存，可用于后续分析\n');
    fprintf('\n');
    fprintf('═══════════════════ 输出文件 ═══════════════════\n');
    fprintf('  1. seedvii_results_LinearSVM.mat (完整结果数据)\n');
    fprintf('  2. seedvii_results.png (可视化图表)\n');
    fprintf('\n');
    fprintf('════════════════════════════════════════════════\n');
    fprintf('运行时间: %s\n', datestr(now, 'yyyy-mm-dd HH:MM:SS'));
    fprintf('════════════════════════════════════════════════\n');
end

%% ========== 辅助函数: 训练线性SVM ==========
function model = trainLinearSVM(features, labels)
    % 线性SVM训练函数
    % 
    % 输入:
    %   features - [N × D] 特征矩阵（已归一化）
    %   labels - [N × 1] 标签向量
    % 输出:
    %   model - 训练好的多分类SVM模型

    [n_samples, n_features] = size(features);
    unique_labels = unique(labels);
    n_classes = length(unique_labels);

    fprintf('线性SVM训练配置:\n');
    fprintf('  数据量: %d样本 × %d特征\n', n_samples, n_features);
    fprintf('  类别数: %d\n', n_classes);

    % 显示类别分布
    fprintf('\n  类别分布:\n');
    for i = 1:n_classes
        count = sum(labels == unique_labels(i));
        fprintf('    类别%d: %d样本 (%.1f%%)\n', ...
            unique_labels(i), count, 100*count/n_samples);
    end

    fprintf('\n模型参数:\n');
    fprintf('  核函数: 线性\n');
    fprintf('  正则化: Ridge (L2)\n');
    fprintf('  Lambda: 自动优化\n');
    fprintf('  编码方式: One-vs-All\n');
    fprintf('  求解器: 自动选择（SPARSA/SGD）\n');

    fprintf('\n开始训练...\n');

    % 创建线性SVM模板
    template = templateLinear(...
        'Learner', 'svm', ...           % SVM学习器
        'Regularization', 'ridge', ...   % L2正则化
        'Lambda', 'auto');               % 自动优化Lambda

    % 训练多分类模型（One-vs-All编码）
    model = fitcecoc(...
        features, labels, ...
        'Learners', template, ...
        'Coding', 'onevsall', ...        % One-vs-All编码
        'Verbose', 1);                    % 显示训练进度

    fprintf('\n✓ 训练完成！\n');
end
