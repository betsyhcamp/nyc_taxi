"""The Training pipeline's model callables, named in config by dotted path.

Notebook callables in ``experimental_models/`` differ: their ``future_x_df`` is the
raw ``ds``-keyed calendar.

``fit_predict_callable(train_df, horizon, freq, future_x_df=None, **hyperparameters)``
runs a backtest fold. tsbricks passes ``hyperparameters`` over ``predict_params`` by
keyword, and ``future_x_df`` only when there is a frame. It returns ``forecast``,
``(forecast, fitted)`` or ``(forecast, fitted, model)``, the forecast holding
``unique_id``, ``ds`` and ``ypred``. With a ``fit_callable``, it fits through it and
passes ``**hyperparameters`` on unchanged, so scored and registered models share one
implementation. Without one, it names every hyperparameter and declares no
``**kwargs``. Either way a misspelled name raises: ``**kwargs`` may carry
hyperparameters only into a strict signature, never into a library constructor or a
sink that discards them. A callable with a thread count names it ``n_jobs``.

``fit_callable(train_df, exog_df=..., **hyperparameters)`` returns the fitted model
and declares no ``**kwargs``, so a mistyped hyperparameter raises.
``save_callable(model_obj, model_dir)`` writes it into the existing, empty
``model_dir`` and returns ``None``.

``future_x_df`` and ``exog_df`` are one frame keyed ``unique_id`` / ``ds`` over every
calendar date, holding only the model's ``exog_features``. Merge it as is.
"""
