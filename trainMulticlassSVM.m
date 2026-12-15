function model = trainMulticlassSVM(features, labels, params)
    % 训练六分类SVM（网格搜索最优参数）

    fprintf('开始网格搜索最优参数...\n');

    % 参数网格
    C_range = [0.1, 1, 10, 100];
    gamma_range = [0.001, 0.01, 0.1, 1];

    best_acc = 0;
    best_C = 1;
    best_gamma = 0.1;

    % 交叉验证
    cv = cvpartition(labels, 'KFold', params.n_folds);

    for C = C_range
        for gamma = gamma_range
            acc = 0;

            for fold = 1:params.n_folds
                train_idx = training(cv, fold);
                val_idx = test(cv, fold);

                template = templateSVM('KernelFunction', 'rbf', ...
                    'BoxConstraint', C, ...
                    'KernelScale', 1/sqrt(gamma), ...
                    'Standardize', false);

                try
                    mdl = fitcecoc(features(train_idx, :), labels(train_idx), ...
                        'Learners', template, ...
                        'Coding', 'onevsone', ...
                        'Verbose', 0);

                    pred = predict(mdl, features(val_idx, :));
                    acc = acc + sum(pred == labels(val_idx)) / length(val_idx);
                catch
                    acc = 0;
                    break;
                end
            end

            acc = acc / params.n_folds;

            if acc > best_acc
                best_acc = acc;
                best_C = C;
                best_gamma = gamma;
                fprintf('  新最优: C=%.2f, gamma=%.3f, CV准确率=%.2f%%\n', C, gamma, acc*100);
            end
        end
    end

    % 使用最优参数训练最终模型
    fprintf('\n使用最优参数训练最终模型: C=%.2f, gamma=%.3f\n', best_C, best_gamma);

    template = templateSVM('KernelFunction', 'rbf', ...
        'BoxConstraint', best_C, ...
        'KernelScale', 1/sqrt(best_gamma), ...
        'Standardize', false);

    model = fitcecoc(features, labels, ...
        'Learners', template, ...
        'Coding', 'onevsone', ...
        'Verbose', 0);
end
