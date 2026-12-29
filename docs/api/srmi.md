# Imputation/SRMI

::: survey_kit.imputation.srmi.SRMI
    options:
        show_root_heading: true
        show_root_full_path: false
        heading_level: 2
        show_source: false
        members:
            - simple_model
            - simple_model_summary
            - add
            - add_category
            - add_two_part
            - pre_check
            - validate
            - run
            - extend
            - load
            - df_implicates
            - warnings
            - convergence
            - plot_convergence
            - plot_imputation_quality
            - plot_propensity
            - Replication
            - Convergence
            - Parallel
            - Storage
            - Bootstrap
            - Defaults

::: survey_kit.imputation.variable.Variable
    options:
        show_root_heading: true
        show_root_full_path: false
        heading_level: 2
        show_source: false
        members:
            - ModelType
            - Class
            - Sample
            - Transforms
            - Predictors
            - PrePost
            - two_part
            - shared_value

::: survey_kit.imputation.household.Household
    options:
        show_root_heading: true
        show_root_full_path: false
        heading_level: 2
        show_source: false
        members:
            - columns
            - partner_columns
            - unit_columns

::: survey_kit.imputation.groups
    options:
        show_root_heading: true
        show_root_full_path: false
        heading_level: 2
        show_source: false
        members:
            - Group
            - shared_value
            - detect_shared_values

::: survey_kit.imputation.parameters.Parameters
    options:
        show_root_heading: true
        show_root_full_path: false
        heading_level: 2
        show_source: false


::: survey_kit.imputation.selection.Selection
    options:
        show_root_heading: true
        show_root_full_path: false
        heading_level: 2

::: survey_kit.imputation.utilities.tuning
    options:
        show_root_heading: true
        show_root_full_path: false
        heading_level: 2
        show_source: false
        members:
            - Tuner
            - HyperparameterSpace
            - IntRange
            - FloatRange
            - Categorical
            - Objective
            - load_tuned_params

::: survey_kit.imputation.evaluation.validation.Validation
    options:
        show_root_heading: true
        show_root_full_path: false
        heading_level: 2
        show_source: false
        members:
            - compare
            - differences
            - save
            - load

::: survey_kit.imputation.evaluation.missingness.Missingness
    options:
        show_root_heading: true
        show_root_full_path: false
        heading_level: 2
        show_source: false

::: survey_kit.imputation.evaluation.scoring
    options:
        show_root_heading: true
        show_root_full_path: false
        heading_level: 2
        show_source: false
        members:
            - score
            - summarize_scores
