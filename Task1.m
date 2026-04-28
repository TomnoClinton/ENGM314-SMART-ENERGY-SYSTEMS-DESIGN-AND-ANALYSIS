%% =========================================================
%  ENGM314 – Project 4: Linear SVM for Technology Selection
%  Task 1: Data Visualisation
%  Dataset: svm_dataset_large_B.csv
%% =========================================================

%% --- Step 1: Load the dataset ---
data = readtable('svm_dataset_large_B.xlsx');

% Extract features and labels
x1 = data.supply_demand_ratio;    % Feature 1 (x-axis)
x2 = data.logistics_cost_index;   % Feature 2 (y-axis)
labels = data.label_choose_tech2; % Class labels (0 = Tech 1, 1 = Tech 2)

%% --- Step 2: Separate the two classes ---
tech1 = labels == 0;   % Boolean index for Technology 1
tech2 = labels == 1;   % Boolean index for Technology 2

%% --- Step 3: Create the scatter plot ---
figure;
hold on;

% Plot Technology 1 points (class 0) in blue circles
scatter(x1(tech1), x2(tech1), 50, 'b', 'o', ...
    'DisplayName', 'Technology 1 (Class 0)', 'LineWidth', 1.2);

% Plot Technology 2 points (class 1) in red triangles
scatter(x1(tech2), x2(tech2), 50, 'r', '^', ...
    'DisplayName', 'Technology 2 (Class 1)', 'LineWidth', 1.2);

%% --- Step 4: Labels, title, legend, grid ---
xlabel('Supply-Demand Ratio', 'FontSize', 12);
ylabel('Logistics Cost Index', 'FontSize', 12);
legend('Location', 'best', 'FontSize', 11);
grid on;
hold off;