"""CPU/GPU checks for all four FFM stages."""

from pathlib import Path
import sys

import torch

try:
    from .ffm import STAGE_CHANNELS, FeatureFusionModule, FourStageFFM
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from test_FFM.ffm import STAGE_CHANNELS, FeatureFusionModule, FourStageFFM


STAGE_SPATIAL_SIZES = (56, 28, 14, 7)


def _make_stage_inputs(device: torch.device, batch_size: int = 2):
    cnn_features = []
    transformer_features = []
    for channels, size in zip(STAGE_CHANNELS, STAGE_SPATIAL_SIZES):
        cnn_features.append(
            torch.randn(batch_size, channels, size, size, device=device))
        transformer_features.append(
            torch.randn(batch_size, channels, size, size, device=device))
    return cnn_features, transformer_features


def test_stage_channel_configuration():
    assert STAGE_CHANNELS == (32, 64, 128, 256)
    model = FourStageFFM()
    assert model.stage_channels == STAGE_CHANNELS
    assert [stage.channels for stage in model.ffm] == list(STAGE_CHANNELS)

    for stage, channels in zip(model.ffm, STAGE_CHANNELS):
        assert stage.channel_mlp[0].in_features == 2 * channels
        assert stage.channel_mlp[0].out_features == channels
        assert stage.channel_mlp[2].out_features == 2 * channels
        assert stage.dwconv3.depthwise.in_channels == 2 * channels
        assert stage.dwconv3.depthwise.groups == 2 * channels
        assert stage.dwconv3.pointwise.out_channels == channels
        assert stage.dwconv5.pointwise.out_channels == channels
        assert stage.dwconv7.pointwise.out_channels == channels


def test_four_stage_forward_and_backward():
    devices = [torch.device('cpu')]
    if torch.cuda.is_available():
        devices.append(torch.device('cuda'))

    for device in devices:
        model = FourStageFFM(feature_residual=True).to(device)
        cnn_features, transformer_features = _make_stage_inputs(device)
        for feature in cnn_features + transformer_features:
            feature.requires_grad_(True)

        cnn_outputs, transformer_outputs = model(
            cnn_features, transformer_features)
        assert len(cnn_outputs) == len(transformer_outputs) == 4

        loss = cnn_outputs[0].new_tensor(0.0)
        for index, (out_c, out_t, in_c, in_t) in enumerate(zip(
                cnn_outputs,
                transformer_outputs,
                cnn_features,
                transformer_features,
        )):
            expected_shape = (
                in_c.shape[0],
                STAGE_CHANNELS[index],
                STAGE_SPATIAL_SIZES[index],
                STAGE_SPATIAL_SIZES[index],
            )
            assert tuple(out_c.shape) == expected_shape
            assert tuple(out_t.shape) == expected_shape
            assert torch.isfinite(out_c).all()
            assert torch.isfinite(out_t).all()
            loss = loss + out_c.square().mean() + out_t.square().mean()

        loss.backward()
        for feature in cnn_features + transformer_features:
            assert feature.grad is not None
            assert torch.isfinite(feature.grad).all()
            assert feature.grad.abs().sum().item() > 0

        assert any(
            parameter.grad is not None
            and torch.isfinite(parameter.grad).all()
            and parameter.grad.abs().sum().item() > 0
            for parameter in model.parameters()
        )
        print(f'[PASS] device={device} channels={STAGE_CHANNELS}')


def test_diagram_modulation_mode():
    model = FeatureFusionModule(channels=32, feature_residual=False)
    f_c = torch.randn(1, 32, 8, 8)
    f_t = torch.randn(1, 32, 8, 8)
    out_c, out_t = model(f_c, f_t)
    assert out_c.shape == f_c.shape
    assert out_t.shape == f_t.shape
    assert torch.isfinite(out_c).all()
    assert torch.isfinite(out_t).all()


def test_invalid_inputs_raise():
    model = FeatureFusionModule(channels=32)
    try:
        model(torch.randn(1, 16, 8, 8), torch.randn(1, 16, 8, 8))
    except ValueError:
        pass
    else:
        raise AssertionError('channel mismatch was not rejected')

    try:
        model(torch.randn(1, 32, 8, 8), torch.randn(1, 32, 4, 8))
    except ValueError:
        pass
    else:
        raise AssertionError('spatial mismatch was not rejected')


if __name__ == '__main__':
    test_stage_channel_configuration()
    test_diagram_modulation_mode()
    test_invalid_inputs_raise()
    test_four_stage_forward_and_backward()

    model = FourStageFFM()
    total_params = sum(parameter.numel() for parameter in model.parameters())
    print(f'FFM total parameters: {total_params:,}')
    for index, stage in enumerate(model.ffm, start=1):
        stage_params = sum(
            parameter.numel() for parameter in stage.parameters())
        print(
            f'Stage {index}: single-branch C={stage.channels}, '
            f'FFM params={stage_params:,}')
    print('All FFM checks passed.')
