function visualizeResults(confusion_mat, true_labels, pred_labels, metrics)
    % 六分类结果可视化（3张子图）

    emotions = {'快乐', '悲伤', '恐惧', '厌恶', '惊讶', '愤怒'};

    figure('Position', [100, 100, 1400, 500], 'Color', 'w');

    %% 子图1: 混淆矩阵
    subplot(1, 3, 1);
    imagesc(confusion_mat);
    colormap(flipud(hot));
    colorbar;

    % 添加数值标签
    for i = 1:6
        for j = 1:6
            val = confusion_mat(i,j);
            if val > max(confusion_mat(:))*0.5
                text_color = 'w';
            else
                text_color = 'k';
            end
            text(j, i, num2str(val), 'HorizontalAlignment', 'center', ...
                'Color', text_color, 'FontSize', 10);
        end
    end

    set(gca, 'XTick', 1:6, 'XTickLabel', emotions, 'XTickLabelRotation', 45);
    set(gca, 'YTick', 1:6, 'YTickLabel', emotions);
    xlabel('预测类别');
    ylabel('真实类别');
    title('混淆矩阵', 'FontWeight', 'bold', 'FontSize', 12);
    axis square;

    %% 子图2: F1分数柱状图
    subplot(1, 3, 2);
    bar(metrics.f1 * 100, 'FaceColor', [0.2 0.6 0.8]);
    set(gca, 'XTickLabel', emotions, 'XTickLabelRotation', 45);
    ylabel('F1分数 (%)');
    title('各类别F1分数', 'FontWeight', 'bold', 'FontSize', 12);
    grid on;
    ylim([0, 100]);

    % 添加数值标签
    for i = 1:6
        text(i, metrics.f1(i)*100 + 3, sprintf('%.1f', metrics.f1(i)*100), ...
            'HorizontalAlignment', 'center', 'FontSize', 9);
    end

    %% 子图3: 精确率-召回率对比
    subplot(1, 3, 3);
    plot(1:6, metrics.precision*100, '-o', 'LineWidth', 2, ...
        'MarkerSize', 8, 'DisplayName', '精确率');
    hold on;
    plot(1:6, metrics.recall*100, '-s', 'LineWidth', 2, ...
        'MarkerSize', 8, 'DisplayName', '召回率');

    set(gca, 'XTick', 1:6, 'XTickLabel', emotions, 'XTickLabelRotation', 45);
    ylabel('百分比 (%)');
    title('精确率与召回率', 'FontWeight', 'bold', 'FontSize', 12);
    legend('Location', 'best');
    grid on;
    ylim([0, 100]);

    %% 保存图片
    saveas(gcf, 'seedvii_results.png');
    fprintf('可视化结果已保存: seedvii_results.png\n');
end
