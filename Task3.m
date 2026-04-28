%% =========================================================
%  ENGM314 – Project 4: Linear SVM for Technology Selection
%  Task 3: Decision Boundary and Margin Visualisation
%  Dataset: svm_dataset_large_B.csv
%% =========================================================

%% --- Step 1: Load data and train SVM (same as Task 2) ---
data = readtable('svm_dataset_large_B.xlsx');

X = [data.supply_demand_ratio, data.logistics_cost_index];
Y = categorical(data.label_choose_tech2);

SVMModel = fitcsvm(X, Y, ...
    'KernelFunction', 'linear', ...
    'BoxConstraint',  1e6, ...
    'Standardize',    false, ...
    'ClassNames',     categorical([0, 1]));

%% --- Step 2: Extract model parameters ---
w  = SVMModel.Beta;
b  = SVMModel.Bias;
SV = SVMModel.SupportVectors;

%% --- Step 3: Define x-axis range for boundary lines ---
x1_range = linspace(min(X(:,1)) - 0.05, max(X(:,1)) + 0.05, 300);

% Decision boundary:  w1*x1 + w2*x2 + b = 0  =>  x2 = -(w1*x1 + b) / w2
x2_boundary = -(w(1)*x1_range + b) / w(2);

% Margin lines:       w1*x1 + w2*x2 + b = +1 and -1
x2_margin_pos = -(w(1)*x1_range + b - 1) / w(2);
x2_margin_neg = -(w(1)*x1_range + b + 1) / w(2);

%% --- Step 4: Separate the two classes ---
tech1 = data.label_choose_tech2 == 0;
tech2 = data.label_choose_tech2 == 1;

%% --- Step 5: Plot everything ---
figure;
hold on;

% Data points
scatter(X(tech1,1), X(tech1,2), 40, 'b', 'o', ...
    'DisplayName', 'Technology 1 (Class 0)', 'LineWidth', 1.2);
scatter(X(tech2,1), X(tech2,2), 40, 'r', '^', ...
    'DisplayName', 'Technology 2 (Class 1)', 'LineWidth', 1.2);

% Decision boundary (solid black)
plot(x1_range, x2_boundary, 'k-',  'LineWidth', 2.0, ...
    'DisplayName', 'Decision Boundary (f=0)');

% Margin lines (dashed black)
plot(x1_range, x2_margin_pos, 'k--', 'LineWidth', 1.4, ...
    'DisplayName', 'Margin (+1)');
plot(x1_range, x2_margin_neg, 'k--', 'LineWidth', 1.4, ...
    'DisplayName', 'Margin (-1)');

% Support vectors (highlighted with black squares)
scatter(SV(:,1), SV(:,2), 120, 'k', 's', ...
    'LineWidth', 2.0, 'DisplayName', 'Support Vectors');

%% --- Step 6: Labels, title, legend, grid ---
xlabel('Supply-Demand Ratio',   'FontSize', 12);
ylabel('Logistics Cost Index',  'FontSize', 12);
legend('Location', 'best', 'FontSize', 10);
grid on;
hold off;

%% --- Step 7: Print margin width ---
margin_width = 2 / norm(w);
fprintf('Margin width = %.6f\n', margin_width);