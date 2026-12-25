from train import train_model

def test_model_accuracy():
    assert train_model() >= 0.08