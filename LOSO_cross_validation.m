function results = LOSO_cross_validation()
    % 留一受试者交叉验证（更可靠的评估）
    
    fprintf('========== 留一受试者交叉验证 ==========\n\n');
    
    data_dir = getenv('SEED_VII_DATA');
    if isempty(data_dir), error('Set SEED_VII_DATA to the local feature folder.'); end
    n_subjects = 20;
    
    all_test_acc = zeros(n_subjects, 1);
    all_test_f1 = zeros(n_subjects, 1);
    
    for test_subj = 1:n_subjects
        fprintf('\n========== 折%d: 测试受试者%d ==========\n', test_subj, test_subj);
        
        % 加载训练受试者（除了test_subj）
        train_features = [];
        train_labels = [];
        
        for subj = 1:n_subjects
            if subj == test_subj
                continue;  % 跳过测试受试者
            end
            
            data_path = fullfile(data_dir, sprintf('%d.mat', subj));
            [features, labels, ~] = loadSEEDVIIData(data_path);
            
            % 过滤中性
            valid_idx = labels > 0;
            train_features = [train_features; features(valid_idx, :)];
            train_labels = [train_labels; labels(valid_idx)];
        end
        
        % 加载测试受试者
        test_path = fullfile(data_dir, sprintf('%d.mat', test_subj));
        [test_features, test_labels, ~] = loadSEEDVIIData(test_path);
        valid_idx = test_labels > 0;
        test_features = test_features(valid_idx, :);
        test_labels = test_labels(valid_idx);
        
        % 预处理
        train_features(isnan(train_features)) = 0;
        train_features(isinf(train_features)) = 0;
        test_features(isnan(test_features)) = 0;
        test_features(isinf(test_features)) = 0;
        
        % 归一化
        [train_norm, mu, sigma] = normalizeFeatures(train_features);
        test_norm = (test_features - mu) ./ sigma;
        test_norm(isnan(test_norm)) = 0;
        
        % 训练线性SVM（快速）
        fprintf('训练...');
        template = templateLinear('Learner', 'svm');
        model = fitcecoc(train_norm, train_labels, ...
            'Learners', template, 'Coding', 'onevsall', 'Verbose', 0);
        
        % 测试
        pred = predict(model, test_norm);
        acc = sum(pred == test_labels) / length(test_labels);
        
        % 计算F1
        cm = confusionmat(test_labels, pred);
        f1_scores = zeros(6, 1);
        for i = 1:6
            tp = cm(i, i);
            fp = sum(cm(:, i)) - tp;
            fn = sum(cm(i, :)) - tp;
            precision = tp / max(tp + fp, eps);
            recall = tp / max(tp + fn, eps);
            f1_scores(i) = 2 * precision * recall / max(precision + recall, eps);
        end
        macro_f1 = mean(f1_scores);
        
        all_test_acc(test_subj) = acc;
        all_test_f1(test_subj) = macro_f1;
        
        fprintf(' 准确率=%.2f%%, F1=%.3f\n', acc*100, macro_f1);
    end
    
    % 统计结果
    fprintf('\n========================================\n');
    fprintf('留一受试者交叉验证结果汇总\n');
    fprintf('========================================\n');
    fprintf('平均准确率: %.2f%% (±%.2f%%)\n', mean(all_test_acc)*100, std(all_test_acc)*100);
    fprintf('平均F1分数: %.3f (±%.3f)\n', mean(all_test_f1), std(all_test_f1));
    fprintf('准确率范围: %.2f%% - %.2f%%\n', min(all_test_acc)*100, max(all_test_acc)*100);
    
    % 保存结果
    results.all_test_acc = all_test_acc;
    results.all_test_f1 = all_test_f1;
    results.mean_acc = mean(all_test_acc);
    results.std_acc = std(all_test_acc);
    results.mean_f1 = mean(all_test_f1);
    
    save('LOSO_results.mat', 'results');
    
    % 绘制每个受试者的准确率
    figure('Position', [100, 100, 800, 400]);
    bar(all_test_acc * 100);
    xlabel('测试受试者ID');
    ylabel('准确率 (%)');
    title('留一受试者交叉验证 - 每个受试者的测试准确率');
    grid on;
    ylim([0, 100]);
    hold on;
    plot([0, 21], [mean(all_test_acc)*100, mean(all_test_acc)*100], 'r--', 'LineWidth', 2);
    legend('个体准确率', '平均准确率');
    saveas(gcf, 'LOSO_results.png');
end
