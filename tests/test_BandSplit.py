from __future__ import annotations

from hunterFormsBS.bands import BandSplit
from tests.dataSamples.bands import dim_inputsAlfa, dim_inputsBeta
from tests.dataSamples.tensors import (
	tensorBandFeaturesAlfa, tensorBandFeaturesAlfaExpected, tensorBandFeaturesBeta, tensorBandFeaturesBetaExpected, tensorWaveformAlfa)
from torch import nn, Tensor
from typing import TYPE_CHECKING
import pytest
import torch

if TYPE_CHECKING:
	from collections.abc import Sequence

@pytest.mark.parametrize(
	('dim', 'dim_inputs', 'x', 'expected'),
	[
		pytest.param(1, dim_inputsAlfa, tensorBandFeaturesAlfa, tensorBandFeaturesAlfaExpected, id='alfa-forward'),
		pytest.param(1, dim_inputsBeta, tensorBandFeaturesBeta, tensorBandFeaturesBetaExpected, id='beta-forward'),
	],
)
def test_BandSplit(dim: int, dim_inputs: Sequence[int], x: Tensor, expected: Tensor) -> None:
	bandSplit: BandSplit = BandSplit(dim=dim, dim_inputs=dim_inputs)

	tensorBandBiases: Tensor = expected.select(dim=0, index=0)
	assert len(bandSplit.to_features) == tensorBandBiases.shape[0], (
		f'BandSplit configured {len(bandSplit.to_features)} projection modules, expected {tensorBandBiases.shape[0]} for {tuple(x.shape)=}.'
	)

	with torch.no_grad():
		for bandIndex, (toFeature, tensorExpectedBandBias) in enumerate(zip(bandSplit.to_features, tensorBandBiases, strict=True)):
			assert isinstance(toFeature, nn.Sequential), (
				f'BandSplit projection module {bandIndex} stored {type(toFeature).__name__}, expected Sequential.'
			)
			linearProjection = toFeature.get_submodule('1')
			assert isinstance(linearProjection, nn.Linear), (
				f'BandSplit projection module {bandIndex} stored {type(linearProjection).__name__}, expected Linear.'
			)
			assert linearProjection.bias is not None, f'BandSplit projection module {bandIndex} did not expose a bias parameter.'
			linearProjection.weight.zero_()
			linearProjection.bias.copy_(tensorExpectedBandBias)

	tensorActualOutput: Tensor = bandSplit.forward(x)
	assert tensorActualOutput.shape == expected.shape, (
		f'BandSplit.forward returned shape {tuple(tensorActualOutput.shape)}, expected {tuple(expected.shape)} for {tuple(x.shape)=}.'
	)
	assert torch.equal(tensorActualOutput, expected), (
		f'BandSplit.forward returned {tensorActualOutput}, expected {expected} for {tuple(x.shape)=}.'
	)

@pytest.mark.parametrize(
	('dim', 'dim_inputs', 'state_dict', 'x', 'expected'),
	[
		pytest.param(
			2
			, [4, 4, 1]
			, {
				'to_features.0.0.gamma': torch.ones(4),
				'to_features.0.1.weight': torch.tensor([[5.0, 10.0, 0.0, 0.0], [0.0, 0.0, -5.0, 5.0]]),
				'to_features.0.1.bias': torch.tensor([0.5, -1.0]),
				'to_features.1.0.gamma': torch.ones(4),
				'to_features.1.1.weight': torch.tensor([[0.0, 5.0, 0.0, 5.0], [10.0, 0.0, 5.0, 0.0]]),
				'to_features.1.1.bias': torch.tensor([2.0, 0.25]),
				'to_features.2.0.gamma': torch.ones(1),
				'to_features.2.1.weight': torch.tensor([[3.0], [-2.0]]),
				'to_features.2.1.bias': torch.tensor([-4.0, 6.0]),
			}
			, torch.tensor([[1.0, 3.0, 3.0, 9.0, 1.0, 1.0, 7.0, 7.0, -8.0], [2.0, 4.0, 4.0, 8.0, 5.0, 1.0, 7.0, 5.0, 3.0]])
			, torch.tensor([[[7.5, 5.0], [10.0, 9.25], [-7.0, 8.0]], [[10.5, 3.0], [8.0, 17.25], [-1.0, 4.0]]])
			, id='bands4_4_1'
		),
	],
)
def test_BandSplitProjection(dim: int, dim_inputs: Sequence[int], state_dict: dict[str, Tensor], x: Tensor, expected: Tensor) -> None:
	bandSplit: BandSplit = BandSplit(dim=dim, dim_inputs=dim_inputs).eval()
	bandSplit.load_state_dict(state_dict)

	torch.testing.assert_close(bandSplit(x), expected, msg=f'BandSplit.forward for {dim=}, {dim_inputs=}, {x=}.\n'.__add__)

@pytest.mark.parametrize('dim', [1, 13], ids=['dim1', 'dim13'])
@pytest.mark.parametrize(
	('dim_inputs', 'x', '次Band', 'indicesBand'),
	[
		pytest.param(dim_inputsAlfa, tensorBandFeaturesAlfa, 0, slice(0, 8), id='alfa-band0'),
		pytest.param(dim_inputsAlfa, tensorBandFeaturesAlfa, 24, slice(192, 208), id='alfa-band24'),
		pytest.param(dim_inputsAlfa, tensorBandFeaturesAlfa, 60, slice(3072, 3584), id='alfa-band60'),
		pytest.param(dim_inputsAlfa, tensorBandFeaturesAlfa, 61, slice(3584, 4100), id='alfa-band61'),
		pytest.param(dim_inputsBeta, tensorBandFeaturesBeta, 0, slice(0, 28), id='beta-band0'),
		pytest.param(dim_inputsBeta, tensorBandFeaturesBeta, 1, slice(28, 52), id='beta-band1'),
		pytest.param(dim_inputsBeta, tensorBandFeaturesBeta, 15, slice(364, 392), id='beta-band15'),
		pytest.param(dim_inputsBeta, tensorBandFeaturesBeta, 59, slice(7396, 7916), id='beta-band59'),
	],
)
def test_BandSplitBandsIndependent(dim: int, dim_inputs: Sequence[int], x: Tensor, 次Band: int, indicesBand: slice) -> None:
	with torch.random.fork_rng():
		torch.manual_seed(89)
		bandSplit: BandSplit = BandSplit(dim=dim, dim_inputs=dim_inputs).eval()

	xBandNegated: Tensor = x.clone()
	xBandNegated[..., indicesBand].neg_()

	changed吗: Tensor = torch.isclose(bandSplit(xBandNegated), bandSplit(x)).logical_not()
	expected: Tensor = torch.zeros_like(changed吗)
	expected[..., 次Band, :] = True

	torch.testing.assert_close(
		changed吗, expected, msg=f'BandSplit.forward changed other features than those of band {次Band} for {dim=}, {indicesBand=}.\n'.__add__
	)

@pytest.mark.parametrize(
	('dim', 'dim_inputs', 'x', 'expected'),
	[
		pytest.param(1, dim_inputsAlfa, tensorBandFeaturesBeta, RuntimeError, id='beta-shape-mismatch'),
		pytest.param(1, dim_inputsAlfa, tensorWaveformAlfa, RuntimeError, id='waveform-shape-mismatch'),
		pytest.param(1, dim_inputsBeta, tensorBandFeaturesAlfa, RuntimeError, id='alfa-shape-mismatch'),
		pytest.param(1, dim_inputsBeta, tensorWaveformAlfa, RuntimeError, id='waveform-shape-mismatch'),
	],
)
def test_BandSplit_exception(dim: int, dim_inputs: Sequence[int], x: Tensor, expected: type[Exception]) -> None:
	bandSplit: BandSplit = BandSplit(dim=dim, dim_inputs=dim_inputs)
	with pytest.raises(expected):
		bandSplit.forward(x)
