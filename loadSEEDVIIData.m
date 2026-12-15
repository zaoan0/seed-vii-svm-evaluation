function [eeg_features, labels, subject_info] = loadSEEDVIIData(data_path)
    % SEED-VII数据加载函数
    % 针对实际数据结构优化: de_LDS_1 到 de_LDS_80
    % 数据格式: [样本数 × 5频段 × 62通道]

    fprintf('正在加载: %s\n', data_path);

    %% 1. 加载数据文件
    data = load(data_path);
    all_fields = fieldnames(data);
    fprintf('文件包含 %d 个变量\n', length(all_fields));

    %% 2. 查找 de_LDS_X 字段（优先使用带LDS平滑的）
    de_lds_fields = {};
    for i = 1:length(all_fields)
        field_name = all_fields{i};
        % 简单字符串匹配: 以 'de_LDS_' 开头
        if startsWith(field_name, 'de_LDS_')
            de_lds_fields{end+1} = field_name;
        end
    end

    % 如果没有 de_LDS，尝试使用 de_X
    if isempty(de_lds_fields)
        fprintf('未找到 de_LDS 字段，尝试使用 de 字段...\n');
        for i = 1:length(all_fields)
            field_name = all_fields{i};
            % 以 'de_' 开头但不是 'de_LDS_'
            if startsWith(field_name, 'de_') && ~startsWith(field_name, 'de_LDS_')
                de_lds_fields{end+1} = field_name;
            end
        end
    end

    if isempty(de_lds_fields)
        error('未找到DE特征字段，请检查文件格式');
    end

    fprintf('找到 %d 个DE特征字段\n', length(de_lds_fields));

    %% 3. 按视频编号排序
    field_numbers = zeros(length(de_lds_fields), 1);
    for i = 1:length(de_lds_fields)
        tokens = regexp(de_lds_fields{i}, '\d+', 'match');
        if ~isempty(tokens)
            field_numbers(i) = str2double(tokens{1});
        else
            field_numbers(i) = i;
        end
    end

    [~, sort_idx] = sort(field_numbers);
    de_lds_fields = de_lds_fields(sort_idx);

    %% 4. 提取特征矩阵
    eeg_features = [];
    trial_lengths = [];

    fprintf('\n提取特征中...\n');
    for i = 1:length(de_lds_fields)
        field_name = de_lds_fields{i};
        trial_data = data.(field_name);

        % 检查维度并处理
        if ndims(trial_data) == 3
            [n_samples, n_bands, n_channels] = size(trial_data);
            trial_data = reshape(trial_data, n_samples, n_bands * n_channels);
        end

        eeg_features = [eeg_features; trial_data];
        trial_lengths = [trial_lengths; size(trial_data, 1)];

        if mod(i, 20) == 0
            fprintf('  已处理 %d/%d 个视频\n', i, length(de_lds_fields));
        end
    end

    fprintf('\n特征提取完成: %d样本 × %d特征\n', size(eeg_features, 1), size(eeg_features, 2));

    %% 5. 生成标签
    n_videos = length(de_lds_fields);

    if n_videos == 80
        video_labels = zeros(80, 1);
        video_labels(1:12) = 1;    % 快乐
        video_labels(13:24) = 2;   % 悲伤
        video_labels(25:36) = 3;   % 恐惧
        video_labels(37:48) = 4;   % 厌恶
        video_labels(49:60) = 5;   % 惊讶
        video_labels(61:72) = 6;   % 愤怒
        video_labels(73:80) = 0;   % 中性
    else
        warning('视频数量不是80，使用默认标签');
        video_labels = mod(0:n_videos-1, 7)';
    end

    labels = [];
    for i = 1:n_videos
        labels = [labels; repmat(video_labels(i), trial_lengths(i), 1)];
    end

    %% 6. 受试者信息
    [~, filename, ~] = fileparts(data_path);
    subject_id = str2double(filename);
    if isnan(subject_id)
        subject_id = 1;
    end

    subject_info.id = subject_id;
    subject_info.n_videos = n_videos;
    subject_info.n_samples = size(eeg_features, 1);
    subject_info.n_features = size(eeg_features, 2);

    %% 7. 输出统计
    fprintf('\n========== 数据统计 ==========\n');
    fprintf('受试者ID: %d\n', subject_info.id);
    fprintf('视频数量: %d\n', subject_info.n_videos);
    fprintf('样本总数: %d\n', subject_info.n_samples);
    fprintf('特征维度: %d\n', subject_info.n_features);

    fprintf('\n标签分布:\n');
    emotions = {'快乐', '悲伤', '恐惧', '厌恶', '惊讶', '愤怒', '中性'};
    for e = 1:6
        count = sum(labels == e);
        if count > 0
            fprintf('  %s (标签%d): %d样本 (%.1f%%)\n', emotions{e}, e, count, 100*count/length(labels));
        end
    end
    count_neutral = sum(labels == 0);
    if count_neutral > 0
        fprintf('  %s (标签0): %d样本 (%.1f%%)\n', emotions{7}, count_neutral, 100*count_neutral/length(labels));
    end

    fprintf('\n✓ 加载成功!\n');
end
