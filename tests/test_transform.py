from __future__ import annotations

from hunterFormsBS.transform import FeedForward
from tests.dataSamples.tensors import (
	tensorFeedForwardAlfa, tensorFeedForwardBeta, tensorFeedForwardExpectedAlfaDim5, tensorFeedForwardExpectedAlfaDim13,
	tensorFeedForwardExpectedBetaDim5, tensorFeedForwardExpectedBetaDim13)
from torch import nn, Tensor
import pytest
import torch

@pytest.mark.parametrize('ff_dropout', [0.0, 0.25], ids=['drop0', 'drop25'])
@pytest.mark.parametrize('ff_mult', [2.0, 4.0], ids=['mult2', 'mult4'])
@pytest.mark.parametrize(
	('dim', 'x', 'expected'),
	[
		pytest.param(5, tensorFeedForwardAlfa, tensorFeedForwardExpectedAlfaDim5, id='dim5-alfa'),
		pytest.param(5, tensorFeedForwardBeta, tensorFeedForwardExpectedBetaDim5, id='dim5-beta'),
		pytest.param(13, tensorFeedForwardAlfa, tensorFeedForwardExpectedAlfaDim13, id='dim13-alfa'),
		pytest.param(13, tensorFeedForwardBeta, tensorFeedForwardExpectedBetaDim13, id='dim13-beta'),
	],
)
def test_FeedForward(dim: int, ff_mult: float, ff_dropout: float, x: Tensor, expected: Tensor) -> None:
	feedForward: FeedForward = FeedForward(dim=dim, ff_mult=ff_mult, ff_dropout=ff_dropout)

	with torch.no_grad():
		firstLinearModule = feedForward.net[1]
		secondLinearModule = feedForward.net[4]
		assert isinstance(firstLinearModule, nn.Linear), (
			f'FeedForward stored {type(firstLinearModule).__name__} at index 1, expected Linear for {dim=}, {ff_mult=}, {ff_dropout=}, {tuple(x.shape)=}.'
		)
		assert isinstance(secondLinearModule, nn.Linear), (
			f'FeedForward stored {type(secondLinearModule).__name__} at index 4, expected Linear for {dim=}, {ff_mult=}, {ff_dropout=}, {tuple(x.shape)=}.'
		)
		firstLinear: nn.Linear = firstLinearModule
		secondLinear: nn.Linear = secondLinearModule
		firstLinear.weight.zero_()
		firstLinear.bias.zero_()
		secondLinear.weight.zero_()
		secondLinear.bias.zero_()

	actual: Tensor = feedForward(x[..., 0:dim])
	assert actual.shape == expected.shape, (
		f'FeedForward.forward returned shape {tuple(actual.shape)}, expected {tuple(expected.shape)} for {dim=}, {ff_mult=}, {ff_dropout=}, {tuple(x.shape)=}.'
	)
	assert torch.equal(actual, expected), (
		f'FeedForward.forward returned {actual}, expected {expected} for {dim=}, {ff_mult=}, {ff_dropout=}, {tuple(x.shape)=}.'
	)

@pytest.mark.parametrize(
	('ff_dropout', 'mode'),
	[
		pytest.param(0.0, False, id='drop0-evaluation'),
		pytest.param(0.25, False, id='drop25-evaluation'),
		pytest.param(1.0, False, id='drop100-evaluation'),
		pytest.param(0.0, True, id='drop0-training'),
	],
)
@pytest.mark.parametrize(
	('dim', 'ff_mult', 'state_dict', 'x', 'expected'),
	[
		pytest.param(
			4
			, 0.5
			, {
				'net.0.gamma': torch.ones(4),
				'net.1.weight': torch.tensor([[2.5, 0.0, 2.5, 0.0], [0.0, -2.5, 0.0, 2.5]]),
				'net.1.bias': torch.tensor([-3.0, -2.0]),
				'net.4.weight': torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [10.0, -10.0]]),
				'net.4.bias': torch.tensor([2.0, 0.5, 0.0, -1.0]),
			}
			, torch.tensor([[[1.0, 3.0, 3.0, 9.0], [2.0, 4.0, 4.0, 8.0]], [[1.0, 1.0, 7.0, 7.0], [-1.0, 5.0, 7.0, 5.0]]])
			, torch.tensor([
				[[1.8413447, 1.3413447, 0.6826895, -11.0], [2.0, 0.5, 0.0, -1.0]],
				[[2.8413447, 1.3413447, 1.6826895, -1.0], [2.0, 0.4544997, -0.0455003, -0.5449974]],
			])
			, id='dim4-mult1Half'
		),
	],
)
def test_FeedForwardProjection(dim: int, ff_mult: float, ff_dropout: float, mode: bool, state_dict: dict[str, Tensor], x: Tensor, expected: Tensor) -> None:
	feedForward: FeedForward = FeedForward(dim=dim, ff_mult=ff_mult, ff_dropout=ff_dropout).train(mode)
	feedForward.load_state_dict(state_dict)

	torch.testing.assert_close(
		feedForward(x), expected, msg=f'FeedForward.forward for {dim=}, {ff_mult=}, {ff_dropout=}, {mode=}, {x=}.\n'.__add__
	)

@pytest.mark.parametrize(
	('ff_dropout', 'expected'),
	[
		pytest.param(0.25, 1.4957240, id='drop25'),
		pytest.param(0.5, 3.3653790, id='drop50'),
	],
)
def test_FeedForwardDropout(ff_dropout: float, expected: float) -> None:
	"""Compare the outputs that survive both dropout layers in training mode.

	(AI generated docstring)

	With one hidden feature and no bias, an output is nonzero only if both layers keep it, and each layer that keeps
	a value divides the value by `1 - ff_dropout`.
	"""
	feedForward: FeedForward = FeedForward(dim=1, ff_mult=1.0, ff_dropout=ff_dropout).train()
	feedForward.load_state_dict({
		'net.0.gamma': torch.ones(1),
		'net.1.weight': torch.ones(1, 1),
		'net.1.bias': torch.zeros(1),
		'net.4.weight': torch.ones(1, 1),
		'net.4.bias': torch.zeros(1),
	})

	with torch.random.fork_rng():
		torch.manual_seed(89)
		actual: Tensor = feedForward(torch.ones(1, 987, 1))

	outputsSurviving: Tensor = actual[actual.nonzero(as_tuple=True)]
	assert 0 < outputsSurviving.numel() < actual.numel(), (
		f'FeedForward.forward kept {outputsSurviving.numel()} of {actual.numel()} outputs in training mode, expected some but not all for {ff_dropout=}.'
	)
	torch.testing.assert_close(
		outputsSurviving, torch.full_like(outputsSurviving, expected), msg=f'FeedForward.forward in training mode for {ff_dropout=}.\n'.__add__
	)

@pytest.mark.parametrize(
	('dim', 'ff_mult', 'ff_dropout', 'x', 'expected'),
	[
		pytest.param(5, 2.0, -0.5, tensorFeedForwardAlfa, ValueError, id='dropout-negative-alfa'),
		pytest.param(5, 2.0, 1.5, tensorFeedForwardBeta, ValueError, id='dropout-too-large-beta'),
		pytest.param(-5, 2.0, 0.0, tensorFeedForwardAlfa, RuntimeError, id='dim-negative-alfa'),
		pytest.param(5, -2.0, 0.0, tensorFeedForwardBeta, RuntimeError, id='mult-negative-beta'),
	],
)
def test_FeedForwardError(dim: int, ff_mult: float, ff_dropout: float, x: Tensor, expected: type[Exception]) -> None:
	with pytest.raises(expected):
		FeedForward(dim=dim, ff_mult=ff_mult, ff_dropout=ff_dropout)
