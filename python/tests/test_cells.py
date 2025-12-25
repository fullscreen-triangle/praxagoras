"""Tests for cells module."""

from __future__ import annotations

import math

import numpy as np
import pytest

from praxagoras.cells.abstract_cell import AbstractCell, CellBoundary, CrossSection2D
from praxagoras.cells.sliding_window import SlidingWindow, WindowEnsemble
from praxagoras.cells.population import CellPopulation, PopulationDynamics
from praxagoras.core.entropy import SEntropyCoordinate


class TestCellBoundary:
    """Tests for CellBoundary."""
    
    def test_contains(self) -> None:
        """Test containment check."""
        center = SEntropyCoordinate(s_k=1.0, s_t=1.0, s_e=1.0)
        boundary = CellBoundary(center=center, radius=1.0)
        
        inside = SEntropyCoordinate(s_k=1.1, s_t=1.0, s_e=1.0)
        outside = SEntropyCoordinate(s_k=10.0, s_t=1.0, s_e=1.0)
        
        assert boundary.contains(inside)
        assert not boundary.contains(outside)
    
    def test_volume(self) -> None:
        """Test volume calculation."""
        center = SEntropyCoordinate(s_k=0.0, s_t=0.0, s_e=0.0)
        boundary = CellBoundary(center=center, radius=1.0)
        expected = (4/3) * math.pi
        assert boundary.volume == pytest.approx(expected)


class TestAbstractCell:
    """Tests for AbstractCell."""
    
    def test_create_typical(self) -> None:
        """Test typical cell creation."""
        rng = np.random.default_rng(42)
        cell = AbstractCell.create_typical(
            n_oscillators=100,
            categorical_levels=5,
            rng=rng,
        )
        assert cell.oscillators.n_oscillators == 100
        assert cell.completion.depth == 5
    
    def test_step(self) -> None:
        """Test cell dynamics step."""
        rng = np.random.default_rng(42)
        cell = AbstractCell.create_typical(rng=rng)
        
        initial_coord = cell.s_coordinate
        cell.step(0.1)
        final_coord = cell.s_coordinate
        
        # Coordinate should have changed
        assert initial_coord.distance_to(final_coord) > 0


class TestCrossSection2D:
    """Tests for CrossSection2D."""
    
    def test_to_full_coordinate(self) -> None:
        """Test extension to 3D."""
        cs = CrossSection2D(s_k=1.0, s_t=2.0)
        full = cs.to_full_coordinate(s_e=3.0)
        
        assert full.s_k == 1.0
        assert full.s_t == 2.0
        assert full.s_e == 3.0


class TestSlidingWindow:
    """Tests for SlidingWindow."""
    
    def test_window_positions(self) -> None:
        """Test window position array."""
        cs = CrossSection2D(s_k=1.0, s_t=1.0)
        window = SlidingWindow(
            cross_section=cs,
            s_e_min=0.0,
            s_e_max=1.0,
            n_positions=11,
        )
        
        positions = window.window_positions
        assert len(positions) == 11
        assert positions[0] == 0.0
        assert positions[-1] == 1.0
    
    def test_entropy_contribution(self) -> None:
        """Test entropy from window."""
        cs = CrossSection2D(s_k=1.0, s_t=1.0)
        window = SlidingWindow(cross_section=cs, n_positions=100)
        
        expected = math.log(100)
        assert window.entropy_contribution() == pytest.approx(expected)
    
    def test_overlap(self) -> None:
        """Test window overlap calculation."""
        cs = CrossSection2D(s_k=1.0, s_t=1.0)
        w1 = SlidingWindow(cross_section=cs, s_e_min=0.0, s_e_max=1.0)
        w2 = SlidingWindow(cross_section=cs, s_e_min=0.5, s_e_max=1.5)
        
        overlap = w1.overlap_with(w2)
        assert 0 < overlap < 1


class TestWindowEnsemble:
    """Tests for WindowEnsemble."""
    
    def test_create_uniform(self) -> None:
        """Test uniform ensemble creation."""
        cs = CrossSection2D(s_k=1.0, s_t=1.0)
        ensemble = WindowEnsemble.create_uniform(
            n_cells=10,
            cross_section=cs,
            s_e_range=(0.0, 10.0),
        )
        
        assert ensemble.n_cells == 10
    
    def test_pathological_probability(self) -> None:
        """Test pathological probability calculation."""
        cs = CrossSection2D(s_k=1.0, s_t=1.0)
        ensemble = WindowEnsemble.create_uniform(n_cells=10, cross_section=cs)
        
        prob = ensemble.pathological_probability(attractor_log_size=5)
        assert 0 <= prob <= 1


class TestCellPopulation:
    """Tests for CellPopulation."""
    
    def test_create_organism(self) -> None:
        """Test organism population creation."""
        pop = CellPopulation.create_organism(
            n_cells=int(1e10),
            n_representative=10,
        )
        assert pop.n_cells == int(1e10)
        assert len(pop.representative_cells) == 10
    
    def test_petos_paradox_resolution(self) -> None:
        """Test that larger organisms don't have higher pathological probability."""
        small_pop = CellPopulation.create_organism(n_cells=int(1e10), n_representative=5)
        large_pop = CellPopulation.create_organism(n_cells=int(1e15), n_representative=5)
        
        attractor_log_size = 10
        
        prob_small = small_pop.pathological_probability(attractor_log_size)
        prob_large = large_pop.pathological_probability(attractor_log_size)
        
        # Larger population should have lower (or equal) probability
        # This is the resolution of Peto's paradox
        assert prob_large <= prob_small


class TestPopulationDynamics:
    """Tests for PopulationDynamics."""
    
    def test_critical_period(self) -> None:
        """Test critical period calculation."""
        pop = CellPopulation.create_organism(n_cells=int(1e10), n_representative=5)
        dynamics = PopulationDynamics(population=pop)
        
        # τ_c ∝ N^{-1/4}
        tau_c = dynamics.critical_reset_period
        expected = (1e10) ** -0.25
        assert tau_c == pytest.approx(expected)
    
    def test_error_dilution_regime(self) -> None:
        """Test error dilution regime detection."""
        pop = CellPopulation.create_organism(n_cells=int(1e10), n_representative=5)
        
        # Long reset period -> error dilution
        dynamics = PopulationDynamics(population=pop, reset_period=1.0)
        assert dynamics.in_error_dilution_regime

