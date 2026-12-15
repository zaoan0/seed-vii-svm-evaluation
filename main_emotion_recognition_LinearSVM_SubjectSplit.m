function main_emotion_recognition_LinearSVM_SubjectSplit()
    % SEED-VII六分类情绪识别 - 线性SVM（按受试者划分版）
    
    clc; clear; close all;
    
    fprintf('========================================\n');
    fprintf('SEED-VII 六分类情绪识别系统\n');
    fprintf('分类器: 线性SVM\n');
    fprintf('数据划分: 按受试者（跨受试者泛化评估）\n');
    fprintf('========================================\n\n');
    
    %% 参数设置
    params = struct();
    params.data_dir = getenv('SEED_VII_DATA');
    if isempty(params.data_dir), error('Set SEED_VII_DATA to the local feature folder.'); end
    params.n_subjects = 20;
    params.n_train_subjects = 18;  % 18个训练，2个测试
    
    fprintf('配置参数:\n');
    fprintf('  总受试者数: %d\n', params.n_subjects);
    fprintf('  训练受试者: %d (受试者1-%d)\n', params.n_train_subjects, params.n_train_subjects);
    fprintf('  测试受试者: %d (受试者%d-%d)\n\n', ...
        params.n_subjects - params.n_train_subjects, params.n_train_subjects+1, params.n_subjects);
    
    %% 步骤1: 分别加载训练集和测试集
    fprintf('========== 步骤1: 数据加载 ==========\n');
    
    % 训练集数据
    train_features = [];
    train_labels = [];
    fprintf('\n加载训练集受试者 (1-%d):\n', params.n_train_subjects);
    
    for subj = 1:params.n_train_subjects
        data_path = fullfile(params.data_dir, sprintf('%d.mat', subj));
        if ~exist(data_path, 'file')
            fprintf('  ✗ 受试者%d: 文件不存在\n', subj);
            continue;
        end
        
        fprintf('  受试者%d...', subj);
        [features, labels, ~] = loadSEEDVIIData(data_path);
        train_features = [train_features; features];
        train_labels = [train_labels; labels];
        fprintf(' ✓ (%d样本)\n', size(features, 1));
    end
    
    % 测试集数据
    test_features = [];
    test_labels = [];
    fprintf('\n加载测试集受试者 (%d-%d):\n', params.n_train_subjects+1, params.n_subjects);
    
    for subj = (params.n_train_subjects+1):params.n_subjects
        data_path = fullfile(params.data_dir, sprintf('%d.mat', subj));
        if ~exist(data_path, 'file')
            fprintf('  ✗ 受试者%d: 文件不存在\n', subj);
            continue;
        end
        
        fprintf('  受试者%d...', subj);
        [features, labels, ~] = loadSEEDVIIData(data_path);
        test_features = [test_features; features];
        test_labels = [test_labels; labels];
        fprintf(' ✓ (%d样本)\n', size(features, 1));
    end
    
    fprintf('\n数据加载完成:\n');
    fprintf('  训练集: %d样本 (来自%d个受试者)\n', size(train_features, 1), params.n_train_subjects);
    fprintf('  测试集: %d样本 (来自%d个受试者)\n', size(test_features, 1), params.n_subjects - params.n_train_subjects);
    
    %% 步骤2: 过滤中性情绪
    fprintf('\n========== 步骤2: 过滤中性情绪 ==========\n');
    
    % 训练集过滤
    train_valid_idx = train_labels > 0;
    train_features = train_features(train_valid_idx, :);
    train_labels = train_labels(train_valid_idx);
    
    % 测试集过滤
    test_valid_idx = test_labels > 0;
    test_features = test_features(test_valid_idx, :);
    test_labels = test_labels(test_valid_idx);
    
    fprintf('过滤后:\n');
    fprintf('  训练集: %d样本（六分类）\n', length(train_labels));
    fprintf('  测试集: %d样本（六分类）\n', length(test_labels));
    
    % 显示训练集类别分布
    fprintf('\n训练集六类情绪分布:\n');
    emotions = {'快乐', '悲伤', '恐惧', '厌恶', '惊讶', '愤怒'};
    for i = 1:6
        count = sum(train_labels == i);
        fprintf('  %s: %d样本 (%.1f%%)\n', emotions{i}, count, 100*count/length(train_labels));
    end
    
    %% 步骤3: 数据预处理
    fprintf('\n========== 步骤3: 数据预处理 ==========\n');
    
    % 训练集预处理
    train_features(isnan(train_features)) = 0;
    train_features(isinf(train_features)) = 0;
    
    % 测试集预处理
    test_features(isnan(test_features)) = 0;
    test_features(isinf(test_features)) = 0;
    
    fprintf('异常值处理完成\n');
    
    %% 步骤4: 特征归一化
    fprintf('\n========== 步骤4: 特征归一化 ==========\n');
    
    % 使用训练集计算归一化参数
    [train_features_norm, mu, sigma] = normalizeFeatures(train_features);
    
    % 使用相同参数归一化测试集
    test_features_norm = (test_features - mu) ./ sigma;
    test_features_norm(isnan(test_features_norm)) = 0;
    test_features_norm(isinf(test_features_norm)) = 0;
    
    fprintf('Z-score归一化完成\n');
    fprintf('  基于训练集的归一化参数应用到测试集\n');
    
    %% 步骤5: 训练线性SVM
    fprintf('\n========== 步骤5: 训练线性SVM ==========\n');
    
    tic;
    model = trainLinearSVM_improved(train_features_norm, train_labels);
    total_train_time = toc;
    
    fprintf('\n总训练时间: %.2f秒\n', total_train_time);
    
    %% 步骤6: 训练集评估
    fprintf('\n========== 步骤6: 训练集评估 ==========\n');
    
    [train_acc, train_cm, ~, train_metrics] = evaluateModel(model, train_features_norm, train_labels);
    
    fprintf('\n训练集性能:\n');
    fprintf('  总体准确率: %.2f%%\n', train_acc * 100);
    fprintf('  宏平均F1: %.3f\n', train_metrics.macro_f1);
    
    %% 步骤7: 测试集评估（关键！跨受试者泛化）
    fprintf('\n========== 步骤7: 测试集评估（跨受试者泛化）==========\n');
    
    [test_acc, test_cm, pred_labels, test_metrics] = evaluateModel(model, test_features_norm, test_labels);
    
    fprintf('\n测试集性能（未见过的受试者）:\n');
    fprintf('  总体准确率: %.2f%%\n', test_acc * 100);
    fprintf('  宏平均F1: %.3f\n', test_metrics.macro_f1);
    
    %% 步骤8: 结果可视化
    fprintf('\n========== 步骤8: 结果可视化 ==========\n');
    
    visualizeResults(test_cm, test_labels, pred_labels, test_metrics);
    fprintf('可视化结果已保存: seedvii_results.png\n');
    
    %% 步骤9: 保存结果
    fprintf('\n========== 步骤9: 保存结果 ==========\n');
    
    results = struct();
    results.model = model;
    results.params = params;
    results.train_acc = train_acc;
    results.test_acc = test_acc;
    results.train_cm = train_cm;
    results.test_cm = test_cm;
    results.train_metrics = train_metrics;
    results.test_metrics = test_metrics;
    results.mu = mu;
    results.sigma = sigma;
    results.classifier = 'LinearSVM';
    results.split_method = 'by_subject';
    results.train_subjects = 1:params.n_train_subjects;
    results.test_subjects = (params.n_train_subjects+1):params.n_subjects;
    results.timestamp = datetime('now');
    
    save('seedvii_results_LinearSVM_SubjectSplit.mat', 'results');
    fprintf('结果已保存: seedvii_results_LinearSVM_SubjectSplit.mat\n');
    
    %% 最终总结
    fprintf('\n========================================\n');
    fprintf('系统运行完成!\n');
    fprintf('========================================\n');
    fprintf('分类器: 线性SVM\n');
    fprintf('数据划分: 按受试者（跨受试者评估）\n');
    fprintf('训练受试者: %d个 (ID: 1-%d)\n', params.n_train_subjects, params.n_train_subjects);
    fprintf('测试受试者: %d个 (ID: %d-%d)\n', ...
        params.n_subjects - params.n_train_subjects, params.n_train_subjects+1, params.n_subjects);
    fprintf('----------------------------------------\n');
    fprintf('训练集准确率: %.2f%%\n', train_acc * 100);
    fprintf('测试集准确率: %.2f%% (真实泛化性能)\n', test_acc * 100);
    fprintf('训练时间: %.2f秒\n', total_train_time);
    fprintf('========================================\n');
    
    %% 性能解读
    fprintf('\n性能解读:\n');
    
    if test_acc > 0.50
        fprintf('  ✓✓ 优秀 - 跨受试者准确率>50%%\n');
        fprintf('     这在情绪识别任务中是优秀的性能\n');
    elseif test_acc > 0.40
        fprintf('  ✓ 良好 - 跨受试者准确率40-50%%\n');
        fprintf('     符合文献中的典型性能范围\n');
    elseif test_acc > 0.30
        fprintf('  ○ 中等 - 跨受试者准确率30-40%%\n');
        fprintf('     说明模型有一定泛化能力，但还有提升空间\n');
    elseif test_acc > 0.20
        fprintf('  △ 基线 - 跨受试者准确率20-30%%\n');
        fprintf('     略好于随机猜测(16.7%%)，但需要改进\n');
    else
        fprintf('  ✗ 需改进 - 跨受试者准确率<20%%\n');
        fprintf('     接近随机猜测，可能存在标签或特征问题\n');
    end
    
    fprintf('\n文献对比参考:\n');
    fprintf('  - 随机猜测: 16.7%% (1/6)\n');
    fprintf('  - 文献基线: 25-35%%\n');
    fprintf('  - 文献良好: 40-55%%\n');
    fprintf('  - 文献优秀: 55-65%%\n');
    
    fprintf('\n注意事项:\n');
    fprintf('  ✓ 无数据泄露 - 训练和测试受试者完全独立\n');
    fprintf('  ✓ 真实性能 - 反映模型对新受试者的泛化能力\n');
    fprintf('  ✓ 适合发论文 - 严格的跨受试者评估协议\n');
    fprintf('  - 性能低于随机划分是正常的（个体差异大）\n');
end

function model = trainLinearSVM_improved(features, labels)
    % 线性SVM训练函数（改进版）
    
    fprintf('\n线性SVM训练配置:\n');
    fprintf('  数据量: %d样本 × %d特征\n', size(features, 1), size(features, 2));
    
    % 检查类别分布
    unique_labels = unique(labels);
    fprintf('  类别数: %d\n', length(unique_labels));
    
    for i = 1:length(unique_labels)
        count = sum(labels == unique_labels(i));
        fprintf('    类别%d: %d样本\n', unique_labels(i), count);
    end
    
    fprintf('\n模型参数:\n');
    fprintf('  学习器: Linear SVM\n');
    fprintf('  正则化: Ridge (L2)\n');
    fprintf('  Lambda: 自动优化\n');
    fprintf('  编码方式: One-vs-All (6个二分类器)\n');
    
    fprintf('\n开始训练...\n');
    
    % 创建线性SVM模板
    template = templateLinear('Learner', 'svm', ...
        'Regularization', 'ridge', ...
        'Lambda', 'auto');
    
    % 训练多分类模型
    model = fitcecoc(features, labels, ...
        'Learners', template, ...
        'Coding', 'onevsall', ...
        'Verbose', 1);  % 显示训练进度
    
    fprintf('\n✓ 训练完成!\n');
end
