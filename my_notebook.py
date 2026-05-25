import marimo

__generated_with = "0.23.6"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Africa Credit Challenge

    The goals of this `starter notebook` are:

    1. How to load data into a `Pandas` dataframe

    2. How to `train` a basic machine learning model

    3. How to `evaluate` the model

    4. How to `save` your __submission__ following the required format.

    <font color="red"><b>Note: This is just a starter notebook. It is by no means an ideal solution.</b></font>
    """)
    return


@app.cell
def _():
    # Import libraries
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import plotly.express as px
    import seaborn as sns
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report, confusion_matrix
    from sklearn.metrics import ConfusionMatrixDisplay
    from sklearn.metrics import f1_score, roc_auc_score
    from sklearn.compose import ColumnTransformer
    from xgboost import XGBClassifier
    import shap
    import optuna
    #from sklearn.preprocessing import StandardScaler
    #from sklearn.ensemble import RandomForestClassifier
    import warnings
    warnings.filterwarnings('ignore')
    return (
        LabelEncoder,
        StandardScaler,
        XGBClassifier,
        classification_report,
        f1_score,
        np,
        optuna,
        pd,
        plt,
        px,
        roc_auc_score,
        shap,
        sns,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Load and Inspect the data
    """)
    return


@app.cell
def _(pd):
    # Loading the train dataset
    train = pd.read_csv('./data/Train.csv')
    economic_ind = pd.read_csv('./data/economic_indicators.csv')
    test = pd.read_csv('./data/Test.csv')
    # Display the first few rows of the datasets and their shape
    # display("Train", train.head(), train.shape, "Test", test.head(), test.shape)
    return economic_ind, test, train


@app.cell
def _(train):
    # Check column types & missing values
    train.info()
    return


@app.cell
def _(train):
    # Are there missing values in the train dataset ?
    print(f"There are {train.isna().sum().sum()} missing values in the data.")
    return


@app.cell
def _(train):
    train
    return


@app.cell
def _(economic_ind):
    economic_ind
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Economic Indicators
    """)
    return


@app.cell
def _(economic_ind):
    # Step 1: unpivot the year columns into rows
    df_long = economic_ind.melt(
        id_vars=["Country", "Indicator"],
        var_name="Year",
        value_name="Value"
    )

    # Step 2: pivot so indicators are columns, (Country, Year) are rows
    economic_ind_pivot_df = df_long.pivot_table(
        index=["Country", "Year"],
        columns="Indicator",
        values="Value",
        aggfunc="first"
    )

    economic_ind_pivot_df.columns.name = None
    economic_ind_pivot_df = economic_ind_pivot_df.reset_index()
    economic_ind_pivot_df["Year"] = economic_ind_pivot_df["Year"].str.replace("YR", "").astype(int)
    economic_ind_pivot_df
    return (economic_ind_pivot_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### EDA
    """)
    return


@app.cell
def _(mo, train):
    ui_feature1_dropdown = mo.ui.dropdown(train.columns.to_list(), value="Total_Amount_to_Repay")
    ui_feature2_dropdown= mo.ui.dropdown(train.columns.to_list(), value="Total_Amount")
    return ui_feature1_dropdown, ui_feature2_dropdown


@app.cell
def _(mo, px, train, ui_feature1_dropdown, ui_feature2_dropdown):
    _fig = px.scatter(
        train,
        x=ui_feature1_dropdown.value,
        y=ui_feature2_dropdown.value,
        color="target",
    )

    mo.vstack([
        ui_feature1_dropdown,
        ui_feature2_dropdown,
        mo.ui.plotly(_fig)
    ])
    return


@app.cell
def _(np, plt, sns):
    def plot_continuous(df, column, transform=None):
        """
        Plots visualizations for a continuous variable, showing the distribution and boxplot for both
        the original and transformed versions of the data.

        Args:
            df (pandas.DataFrame): The DataFrame containing the data.
            column (str): The column name of the continuous variable to plot.
            transform (str, optional): Transformation to apply to the data before plotting.
                                      Accepted values are 'log' or 'sqrt'. Default is None, which means no transformation.

        This function generates:
            - A histogram with a kernel density estimate (KDE) for the original data.
            - A boxplot for the original data.
            - If a transformation is specified ('log' or 'sqrt'):
                - A histogram with a KDE for the transformed data.
                - A boxplot for the transformed data.
        """
        # Create subplots for visualizations
        fig, axs = plt.subplots(2, 2, figsize=(15, 15))

        # Original data plots
        sns.histplot(df[column], kde=True, ax=axs[0, 0])
        axs[0, 0].set_title(f'Distribution of {column}')
        axs[0, 0].set_xlabel(column)

        sns.boxplot(y=df[column], ax=axs[1, 0])
        axs[1, 0].set_title(f'Box Plot of {column}')
        axs[1, 0].set_ylabel(column)

        # Transformations (log or square root)
        if transform == 'log':
            transformed_data = np.log1p(df[column])  # log1p handles log(0) gracefully
            transform_label = 'Log'
        elif transform == 'sqrt':
            transformed_data = np.sqrt(df[column])  # Square root transformation
            transform_label = 'Square Root'
        else:
            transformed_data = None  # No transformation if not specified

        # If transformed data exists, generate corresponding plots
        if transformed_data is not None:
            sns.histplot(transformed_data, kde=True, ax=axs[0, 1])
            axs[0, 1].set_title(f'{transform_label} Distribution of {column}')
            axs[0, 1].set_xlabel(f'{transform_label}({column})')

            sns.boxplot(y=transformed_data, ax=axs[1, 1])
            axs[1, 1].set_title(f'{transform_label} Box Plot of {column}')
            axs[1, 1].set_ylabel(f'{transform_label}({column})')
        else:
            # If no transformation, remove the second set of axes
            for ax in [axs[0, 1], axs[1, 1]]:
                ax.remove()

        # Adjust layout to prevent overlap
        plt.tight_layout()
        plt.show()


    def plot_categorical(df, column):
        """
        Plots visualizations for a categorical variable, including a bar plot and a pie chart.

        Args:
            df (pandas.DataFrame): The DataFrame containing the data.
            column (str): The column name of the categorical variable to plot.

        This function generates:
            - A bar plot showing the counts of each category in the specified column.
            - A pie chart showing the relative proportions of each category.
        """
        # Create subplots for visualizations
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

        # Bar plot showing counts of each category
        value_counts = df[column].value_counts()
        sns.barplot(x=value_counts.index, y=value_counts.values, ax=ax1)
        ax1.set_title(f'Bar Plot of {column}')
        ax1.set_xlabel(column)
        ax1.set_ylabel('Count')
        ax1.tick_params(axis='x', rotation=45)  # Rotate x-axis labels for better readability

        # Pie chart showing percentage distribution of each category
        ax2.pie(value_counts.values, labels=value_counts.index, autopct='%1.1f%%')
        ax2.set_title(f'Pie Chart of {column}')

        # Adjust layout to prevent overlap
        plt.tight_layout()
        plt.show()

    return plot_categorical, plot_continuous


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Categorical exploration
    """)
    return


@app.cell
def _(plot_categorical, train):
    plot_categorical(train, 'country_id')
    return


@app.cell
def _(plot_categorical, test):
    plot_categorical(test, 'country_id')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ##### This shows that test has a new country, ghana so one of the goals is to build a solution that can generalize well in new regions
    """)
    return


@app.cell
def _(plot_categorical, train):
    plot_categorical(train, 'lender_id')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ##### You can exploree more of the categorical columns as well
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### TARGET EXPLORATION
    """)
    return


@app.cell
def _(plot_categorical, train):
    plot_categorical(train, 'target')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ##### You can see the dataset is highly imbalanced , and this is expected in loan default scenarios, So find  ways to deal with the  imbalance
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### CONTINUOUS COLUMN EXPLORATION
    """)
    return


@app.cell
def _(plot_continuous, train):
    plot_continuous(train, 'Total_Amount')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Are those outliers?
    ##### You can explore more of the given numerical columns as well
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Feature Engineering
    * So here we are going to concatenate both the train and test so that we can do the processing once instead of repeating for each
    """)
    return


@app.cell
def _(LabelEncoder, economic_ind_pivot_df, np, pd, test, train):
    data = pd.concat([train, test]).reset_index(drop=True)

    # Convert the datetime columns appropriately
    date_cols = ['disbursement_date', 'due_date']
    for _col in date_cols:
        data[_col] = pd.to_datetime(data[_col])
        # Extract month, day, and year from the date columns
        data[_col+'_month'] = data[_col].dt.month
        data[_col+'_day'] = data[_col].dt.day
        data[_col+'_year'] = data[_col].dt.year

    data["interest_and_fees"] = data["Total_Amount_to_Repay"] - data["Total_Amount"]
    data["daily_repayment"] = data["Total_Amount_to_Repay"] / data["duration"]

    data = data.merge(
        economic_ind_pivot_df,
        how="left",
        left_on=["country_id", "disbursement_date_year"],
        right_on=["Country", "Year"],
    )

    # Select all categorical columns from the dataset and label encode them or one hot encode
    cat_cols = data.select_dtypes(include='object').columns
    num_cols = [col for col in data.select_dtypes(include='number').columns if col not in ['target']]
    print(f"The categorical columns are: {cat_cols}.")
    print("-"* 100)
    print(f"The numerical columns are: {num_cols}")
    print("-"* 100)
    # we are going to one  hot encode the loan type
    data = pd.get_dummies(data, columns=['loan_type'], prefix='loan_type', drop_first=False)
    # Convert all the columns with prefix loan_type_ to 0/1 instead of False/True
    loan_type_cols = [col for col in data.columns if col.startswith('loan_type_')]
    data[loan_type_cols] = data[loan_type_cols].astype(int)

    # Label-encoding for the other remaining categorical columns
    le = LabelEncoder()
    for col in [col for col in cat_cols if col not in ['loan_type', 'ID']]:
        data[col] = le.fit_transform(data[col])


    # deal with numerical columns: we saw loan amount is  highly right skewed for this we can log transform it
    data['Total_Amount_log'] = np.log1p(data['Total_Amount']) # study other numerical columns and see if they are skewed as well

    # Splitting the data back into train and test
    train_df = data[data['ID'].isin(train['ID'].unique())]

    test_df = data[data['ID'].isin(test['ID'].unique())]

    # we are also going to drop the country id as we saw we have only one country in train
    features_for_modelling = [col for col in train_df.columns if col not in date_cols + ['ID', 'target', 'country_id']]

    # Check if the new datasets have the same rows as train and test datasets
    print(f"The shape of train_df is: {train_df.shape}")
    print(f"The shape of test_df is: {test_df.shape}")
    print(f"The shape of train is: {train.shape}")
    print(f"The shape of test is: {test.shape}")
    print(f"The features for modelling are:\n{features_for_modelling}")
    return features_for_modelling, test_df, train_df


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### CROSS VALIDATION
    * Here we are going to use a simple train test split but due to the imbalance try other robust methods like StratifiedKFold
    """)
    return


@app.cell
def _(features_for_modelling, train, train_df):
    from sklearn.model_selection import train_test_split
    X_train, X_valid, y_train, y_valid = train_test_split(train_df[features_for_modelling], train['target'], stratify=train['target'], shuffle=True, random_state=42)
    print(X_train.shape, X_valid.shape, y_train.shape, y_valid.shape)
    return X_train, X_valid, y_train, y_valid


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Initialisation & Model Training
    """)
    return


@app.cell
def _(
    StandardScaler,
    XGBClassifier,
    X_train,
    X_valid,
    classification_report,
    f1_score,
    roc_auc_score,
    xgb_params,
    y_train,
    y_valid,
):
    # Standard Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_valid_scaled = scaler.transform(X_valid)

    # Logistic Regression Classifier
    clf = XGBClassifier(
        random_state=42,
        scale_pos_weight=53.0,
        **xgb_params,
    )
    clf.fit(X_train, y_train)

    # Predictions
    y_pred = clf.predict(X_valid)
    y_pred_proba = clf.predict_proba(X_valid)[:, 1]

    # Evaluation Metrics
    f1 = f1_score(y_valid, y_pred)
    roc_auc = roc_auc_score(y_valid, y_pred_proba)

    print(f"F1 Score: {f1:.4f}")
    print(f"ROC AUC Score: {roc_auc:.4f}")
    print("\nClassification Report:\n", classification_report(y_valid, y_pred))

    # Confusion Matrix
    # Confusion Matrix Visualization
    # _fig = ConfusionMatrixDisplay.from_predictions(
    #     y_valid,
    #     y_pred,
    #     display_labels=clf.classes_,
    #     cmap=plt.cm.Blues
    # )

    # mo.ui.matplotlib(_fig)
    return (clf,)


@app.cell
def _(XGBClassifier, X_train, X_valid, f1_score, optuna, y_train, y_valid):
    def objective(trial: optuna.Trial):

        model = XGBClassifier(
            max_depth=trial.suggest_int("max_depth", 3, 12),
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            n_estimators=trial.suggest_int("n_estimators", 100, 1000, step=100),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 100),
            gamma=trial.suggest_float("gamma", 0, 5),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-8, 10, log=True),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-8, 10, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            max_delta_step=trial.suggest_int("max_delta_step", 0, 10),
            scale_pos_weights=53.0,
            enable_categorical=True,
            random_state=42,
        )

        model.fit(X_train, y_train)

        y_pred = model.predict(X_valid)

        f1 = f1_score(y_valid, y_pred, average='weighted')

        return f1

    return (objective,)


@app.cell
def _(objective, optuna):
    study = optuna.create_study(
        direction="maximize"
    )
    study.optimize(objective, n_trials=50, show_progress_bar=True, n_jobs=4)
    return (study,)


@app.cell
def _(study):
    xgb_params = study.best_params
    return (xgb_params,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### FEATURE IMPORTANCE
    """)
    return


@app.cell
def _(clf, features_for_modelling, np, pd, plt):
    # Feature Importance

    # Get the absolute values of the coefficients
    feature_importances = np.abs(clf.feature_importances_).flatten()

    # Create a DataFrame for feature importance
    importance_df = pd.DataFrame({
        'Feature': features_for_modelling,
        'Importance': feature_importances
    })

    # Sort by importance
    importance_df = importance_df.sort_values(by='Importance', ascending=False).head(20)

    # Plot the top 20 feature importances
    plt.figure(figsize=(10, 8))
    plt.barh(importance_df['Feature'], importance_df['Importance'], color='skyblue')
    plt.gca().invert_yaxis()  # To display the most important feature at the top
    plt.xlabel('Feature Importance')
    plt.title('Top 20 Feature Importances')
    plt.show()
    return


@app.cell
def _(X_valid, clf, shap):
    explainer = shap.TreeExplainer(clf, feature_perturbation="tree_path_dependent")
    shap_values = explainer.shap_values(X_valid)
    return (shap_values,)


@app.cell
def _(X_valid, plt, shap, shap_values):
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_valid, show=False)
    plt.show()
    return


@app.cell
def _(X_valid, shap, shap_values):
    shap.dependence_plot("interest_and_fees", shap_values, X_valid)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Model Prediction & Inference
    """)
    return


@app.cell
def _(XGBClassifier, features_for_modelling, train, train_df, xgb_params):
    final_model = XGBClassifier(
        random_state=42,
        scale_pos_weight=53.0,
        **xgb_params,
    )
    final_model.fit(train_df[features_for_modelling], train["target"])
    return (final_model,)


@app.cell
def _(features_for_modelling, final_model, test_df):
    # Make predictions on the test dataset
    test_predictions = final_model.predict(test_df[features_for_modelling])
    test_predictions_proba = final_model.predict_proba(test_df[features_for_modelling])[:, 1]

    # Save the predictions to a CSV file

    test_df['target'] = test_predictions
    sub =  test_df[['ID', 'target']]
    sub.head()
    return (sub,)


@app.cell
def _(sub):
    import datetime as dt

    date_str = dt.datetime.strftime(dt.datetime.now(), "%Y%m%d%H%M%S")

    sub.to_csv(f'./predictions/xgb_{date_str}.csv', index=False)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### To Do
    * Handle imbalance
    * Do more feature engineering
    * Use more sophisticated machine learning algorithms
    ##### Good luck
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    train['target].value_counts()
    """)
    return


if __name__ == "__main__":
    app.run()
