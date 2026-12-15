function [normalized_features, mu, sigma] = normalizeFeatures(features)
    % Z-score标准化
    % 输入: features [样本数 × 特征数]
    % 输出: normalized_features [样本数 × 特征数], mu, sigma

    mu = mean(features, 1, 'omitnan');
    sigma = std(features, 0, 1, 'omitnan');

    % 防止除以0
    sigma(sigma < 1e-10) = 1;

    normalized_features = (features - mu) ./ sigma;
    normalized_features(isnan(normalized_features)) = 0;
end
