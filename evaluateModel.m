function [accuracy, confusion_mat, pred_labels, metrics] = evaluateModel(model, features, labels)
    % 评估六分类模型性能

    emotions = {'快乐', '悲伤', '恐惧', '厌恶', '惊讶', '愤怒'};

    % 预测
    pred_labels = predict(model, features);

    % 准确率
    accuracy = sum(pred_labels == labels) / length(labels);

    % 混淆矩阵
    confusion_mat = confusionmat(labels, pred_labels);

    fprintf('总体准确率: %.2f%%\n\n', accuracy*100);

    % 每类指标
    fprintf('%-8s  %-10s  %-10s  %-10s\n', '类别', '精确率', '召回率', 'F1分数');
    fprintf('%s\n', repmat('-', 1, 50));

    metrics = struct();
    metrics.precision = zeros(6, 1);
    metrics.recall = zeros(6, 1);
    metrics.f1 = zeros(6, 1);

    for i = 1:6
        tp = confusion_mat(i, i);
        fp = sum(confusion_mat(:, i)) - tp;
        fn = sum(confusion_mat(i, :)) - tp;

        precision = tp / max(tp + fp, eps);
        recall = tp / max(tp + fn, eps);
        f1 = 2 * precision * recall / max(precision + recall, eps);

        metrics.precision(i) = precision;
        metrics.recall(i) = recall;
        metrics.f1(i) = f1;

        fprintf('%-8s  %9.2f%%  %9.2f%%  %9.3f\n', ...
            emotions{i}, precision*100, recall*100, f1);
    end

    metrics.macro_f1 = mean(metrics.f1);
    fprintf('\n宏平均F1: %.3f\n', metrics.macro_f1);
end
