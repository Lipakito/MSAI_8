%% Лабораторна робота №8. Засоби ідентифікації природної мови з використанням засобів ШІ
% Варіант 19: похибка навчання 0.000001, 5000 епох, 1 вихід.
% Аналог програми main.m / record.m / training.m / enterence.m з методички.
% Звукові зразки: Free Spoken Digit Dataset (папка data, 8 кГц).
% Голосовий пароль - слово "seven" диктора jackson; чужі - інші слова jackson і "seven" інших дикторів.
clc; clear; close all;
set(0, 'DefaultFigureVisible', 'off');
here = fileparts(mfilename('fullpath')); if isempty(here), here = pwd; end
figdir = fullfile(here, 'figures'); if ~exist(figdir, 'dir'), mkdir(figdir); end
diary(fullfile(here, 'output.txt')); diary on;
rng(19);

%% 1. Формування звукових образів (Sample Formation)
N = 8000; FS = 8000;
files = dir(fullfile(here, 'data', '*.wav'));
n = numel(files);
waves = zeros(n, N); digit = zeros(n, 1); speaker = strings(n, 1);
for i = 1:n
    x = audioread(fullfile(files(i).folder, files(i).name));
    x = x(:, 1) / max(abs(x(:, 1)));          % нормалізація
    s = find(abs(x) > 0.1, 1);                % початок слова за порогом 0.1 (як у record.m)
    x = x(s:min(end, s+N-1));
    waves(i, 1:numel(x)) = x;
    parts = split(erase(files(i).name, '.wav'), '_');
    digit(i) = str2double(parts{1}); speaker(i) = parts{2};
end
target = double(digit == 7 & speaker == "jackson");
fprintf('Усього зразків: %d, з них голосовий пароль: %d\n', n, sum(target));

pos = find(target == 1); neg = find(target == 0);
fig = figure('Position', [100 100 1500 500]);
for k = 1:10
    subplot(2, 5, k); plot(waves(pos(k), :)); grid on; title(sprintf('%d of 10', k)); ylim([-1 1]);
end
sgtitle('Sample Formation: 10 зразків голосового пароля'); saveas(fig, fullfile(figdir, 'fig1_samples.png'));

ex = [pos(1), find(digit == 3 & speaker == "jackson", 1), find(digit == 7 & speaker == "george", 1), find(digit == 7 & speaker == "theo", 1)];
tt = {'пароль: seven, jackson', 'чужий: three, jackson', 'чужий: seven, george', 'чужий: seven, theo'};
fig = figure('Position', [100 100 1600 600]);
for k = 1:4
    subplot(2, 4, k); plot(waves(ex(k), :)); grid on; title(tt{k});
    subplot(2, 4, 4 + k); spectrogram(waves(ex(k), :), 256, 128, 256, FS, 'yaxis'); colorbar off;
end
saveas(fig, fullfile(figdir, 'fig2_spectrograms.png'));

%% 2. Ознаки: А - сирий сигнал (як у методичці), Б - спектральні ознаки 20 смуг x 10 відрізків
feats = zeros(n, 200);
for i = 1:n
    feats(i, :) = spectral_features(waves(i, :), FS);
end

%% 3. Навчальна (10 паролів + 30 чужих) і тестова вибірки
pos = pos(randperm(numel(pos))); neg = neg(randperm(numel(neg)));
tr_idx = [pos(1:10); neg(1:30)];
te_idx = [pos(11:end); neg(31:end)];
fprintf('Навчання: %d (пароль %d), перевірка: %d (пароль %d)\n', numel(tr_idx), sum(target(tr_idx)), numel(te_idx), sum(target(te_idx)));

%% 4. Навчання мережі (Training NN): [10 1], {'logsig' 'logsig'}, traingdx, SSE goal 1e-6, 5000 епох
[netA, trA] = train_voice_net(waves(tr_idx, :)', target(tr_idx)', 10);
fprintf('Варіант А (сирий сигнал): епох = %d, SSE = %.2e\n', trA.num_epochs, trA.perf(end));
[netB, trB] = train_voice_net(feats(tr_idx, :)', target(tr_idx)', 10);
fprintf('Варіант Б (спектр):       епох = %d, SSE = %.2e\n', trB.num_epochs, trB.perf(end));
fig = figure; semilogy(trA.epoch, trA.perf, trB.epoch, trB.perf); yline(1e-6, ':k'); grid on;
legend('А: сирий сигнал', 'Б: спектральні ознаки', 'Goal'); xlabel('Epochs'); ylabel('Sum-Squared Error');
title('Proces of Training Neural Network'); saveas(fig, fullfile(figdir, 'fig3_training.png'));

%% 5. Симуляція (Simulation of NN): вихід > 0.5 -> Access
outA = netA(waves(te_idx, :)'); outB = netB(feats(te_idx, :)');
yt = target(te_idx)';
rA = metrics(outA, yt); rB = metrics(outB, yt);
Tsim = array2table([rA; rB], 'VariableNames', {'Accuracy', 'TPR_password_accepted', 'FAR_strangers_accepted', 'TP', 'FN', 'FP', 'TN'}, ...
    'RowNames', {'A_raw_signal', 'B_spectrum'});
disp(Tsim);

g1 = yt == 1; g2 = speaker(te_idx)' == "jackson" & yt == 0; g3 = speaker(te_idx)' ~= "jackson";
fig = figure('Position', [100 100 1400 450]);
outs = {outA, outB}; ttl = {'А: сирий сигнал', 'Б: спектральні ознаки'};
for k = 1:2
    subplot(1, 2, k); edges = 0:0.05:1;
    histogram(outs{k}(g1), edges); hold on; histogram(outs{k}(g2), edges); histogram(outs{k}(g3), edges);
    xline(0.5, '--k'); legend('пароль', 'інші слова jackson', 'seven інших дикторів'); title(['Вихід мережі: ' ttl{k}]);
end
saveas(fig, fullfile(figdir, 'fig4_outputs.png'));

demo = [find(g1, 2), find(g2, 2), find(g3, 2)];
fig = figure('Position', [100 100 1500 600]);
for k = 1:6
    i = te_idx(demo(k)); o = outB(demo(k));
    subplot(2, 3, k); plot(waves(i, :)); grid on;
    if o > 0.5, msg = 'ACCESS'; col = [0 0.5 0]; else, msg = 'DENIED'; col = [0.85 0 0]; end
    title(sprintf('%d\\_%s: Results are [%.5f] -> %s', digit(i), speaker(i), o, msg), 'Color', col);
end
saveas(fig, fullfile(figdir, 'fig5_simulation.png'));

%% 6. Експериментальний підбір параметрів мережі (5 запусків на структуру)
hid = [3 5 10 20 40]; R = zeros(numel(hid), 5, 4);
for h = 1:numel(hid)
    for s = 1:5
        rng(s);
        [net, tr] = train_voice_net(feats(tr_idx, :)', target(tr_idx)', hid(h));
        r = metrics(net(feats(te_idx, :)'), yt);
        R(h, s, :) = [tr.num_epochs r(1:3)];
    end
end
M = squeeze(mean(R, 2)); S = std(R(:, :, 2), 0, 2);
Texp = array2table([M S], 'VariableNames', {'Epochs', 'Accuracy', 'TPR', 'FAR', 'Accuracy_std'}, ...
    'RowNames', arrayfun(@(h) sprintf('[%d 1]', h), hid, 'UniformOutput', false));
disp(Texp); writetable(Texp, fullfile(here, 'structures.csv'), 'WriteRowNames', true);
fig = figure; errorbar(1:numel(hid), M(:, 2), S, '-o'); hold on; plot(1:numel(hid), M(:, 3), '-s', 1:numel(hid), M(:, 4), '-^');
set(gca, 'XTick', 1:numel(hid), 'XTickLabel', Texp.Properties.RowNames); ylim([0 1.05]); grid on;
legend('Точність', 'Пароль прийнято (TPR)', 'Чужих пропущено (FAR)', 'Location', 'east');
xlabel('Структура мережі'); title('Підбір кількості нейронів прихованого шару');
saveas(fig, fullfile(figdir, 'fig6_structures.png'));
diary off;

%% ---------------- Допоміжні функції ----------------
function f = spectral_features(x, FS)
    [~, ~, ~, P] = spectrogram(x, 256, 128, 256, FS);
    fb = round(linspace(0, size(P, 1), 21)); tb = round(linspace(0, size(P, 2), 11));
    E = zeros(20, 10);
    for a = 1:20
        for b = 1:10
            E(a, b) = mean(P(fb(a)+1:fb(a+1), tb(b)+1:tb(b+1)), 'all');
        end
    end
    f = log10(E(:)' + 1e-10);
end

function [net, tr] = train_voice_net(X, T, hidden)
    net = feedforwardnet(hidden, 'traingdx');
    net.layers{1}.transferFcn = 'logsig';
    net.layers{2}.transferFcn = 'logsig';
    net.performFcn = 'sse';
    net.divideFcn = 'dividetrain';
    net.outputs{2}.processFcns = {};
    net.trainParam.goal = 1e-6;
    net.trainParam.epochs = 5000;
    net.trainParam.mc = 0.95;
    net.trainParam.max_fail = 5000;
    net.trainParam.min_grad = 1e-12;
    net.trainParam.showWindow = false;
    net.trainParam.showCommandLine = false;
    [net, tr] = train(net, X, T);
end

function r = metrics(out, yt)
    p = double(out > 0.5);
    TP = sum(p == 1 & yt == 1); FN = sum(p == 0 & yt == 1);
    FP = sum(p == 1 & yt == 0); TN = sum(p == 0 & yt == 0);
    r = [mean(p == yt), TP/(TP+FN), FP/(FP+TN), TP, FN, FP, TN];
end
