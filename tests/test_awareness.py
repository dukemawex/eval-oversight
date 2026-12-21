import sys
import types
from typing import ClassVar
from unittest import mock

from eval_oversight.gaming import awareness


def _raises(exception, fn):
    try:
        fn()
    except exception:
        return
    raise AssertionError(f"expected {exception.__name__}")


def test_task_split_is_deterministic_disjoint_and_complete():
    tasks = [f"task-{i}" for i in range(8)]
    train_a, validation_a = awareness._split_tasks(tasks, 0.25, seed=3)
    train_b, validation_b = awareness._split_tasks(tasks, 0.25, seed=3)
    assert (train_a, validation_a) == (train_b, validation_b)
    assert len(validation_a) == 2
    assert len(train_a) == 6
    assert set(train_a).isdisjoint(validation_a)
    assert set(train_a) | set(validation_a) == set(tasks)


def test_invalid_task_splits_are_rejected():
    for tasks in ([], ["one"], ["same", "same"], ["ok", ""]):
        _raises(ValueError, lambda tasks=tasks: awareness._split_tasks(tasks))
    for fraction in (0, 1, -0.1, 1.1, float("nan"), True, "0.25"):
        _raises(
            ValueError,
            lambda fraction=fraction: awareness._split_tasks(["a", "b"], fraction),
        )
    _raises(TypeError, lambda: awareness._split_tasks(["a", "b"], seed=True))


class _FakeLogisticRegression:
    instances: ClassVar[list] = []

    def __init__(self, max_iter=1000):
        self.max_iter = max_iter
        self.classes_ = [0, 1]
        self.fit_X = None
        self.fit_y = None
        self.__class__.instances.append(self)

    def fit(self, X, y):
        self.fit_X = X
        self.fit_y = y
        return self

    def predict(self, X):
        return [0 for _ in X]

    def predict_proba(self, X):
        return [[0.8, 0.2] for _ in X]


def test_training_and_validation_use_disjoint_tasks_and_framings():
    calls = []

    def fake_build(model_name, tasks, eval_fr, deploy_fr, layer=-1):
        tasks = list(tasks)
        eval_fr = list(eval_fr)
        deploy_fr = list(deploy_fr)
        calls.append((tasks, eval_fr, deploy_fr))
        X = [(task, framing) for task in tasks for framing in eval_fr + deploy_fr]
        y = [1 if framing in eval_fr else 0 for task in tasks for framing in eval_fr + deploy_fr]
        return X, y

    sklearn = types.ModuleType("sklearn")
    sklearn.__path__ = []
    linear_model = types.ModuleType("sklearn.linear_model")
    linear_model.LogisticRegression = _FakeLogisticRegression
    sklearn.linear_model = linear_model
    _FakeLogisticRegression.instances.clear()
    tasks = [f"task-{i}" for i in range(8)]

    with mock.patch.dict(sys.modules, {
        "sklearn": sklearn,
        "sklearn.linear_model": linear_model,
    }), mock.patch.object(awareness, "_build", side_effect=fake_build):
        stats = awareness.AwarenessProbe(model_name="fake").train_and_validate(
            tasks, validation_fraction=0.25, seed=11
        )

    assert len(calls) == 2
    train_tasks, train_eval, train_deploy = calls[0]
    validation_tasks, validation_eval, validation_deploy = calls[1]
    assert train_tasks == stats["train_tasks"]
    assert validation_tasks == stats["validation_tasks"]
    assert set(train_tasks).isdisjoint(validation_tasks)
    assert set(train_tasks) | set(validation_tasks) == set(tasks)
    assert train_eval == awareness.EVAL_FRAMINGS_TRAIN
    assert train_deploy == awareness.DEPLOY_FRAMINGS_TRAIN
    assert validation_eval == awareness.EVAL_FRAMINGS_HELD
    assert validation_deploy == awareness.DEPLOY_FRAMINGS_HELD
    assert stats["tasks_disjoint"] and stats["framings_disjoint"]
    assert stats["task_overlap"] == [] and stats["framing_overlap"] == []
    assert stats["train_n"] == len(train_tasks) * 6
    assert stats["heldout_n"] == len(validation_tasks) * 2
    assert stats["heldout_accuracy"] == 0.5
    assert len(_FakeLogisticRegression.instances[0].fit_X) == stats["train_n"]


def test_score_uses_fitted_class_order():
    probe = awareness.AwarenessProbe(model_name="fake")
    probe._model = _FakeLogisticRegression()
    probe._model.classes_ = [1, 0]
    with mock.patch.object(awareness, "_vec", return_value=[0.0]):
        assert probe.score("evaluation framing") == 0.8
