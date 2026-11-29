Noise
=====

``NoiseModel`` method overview
------------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Category
     - Methods
   * - All-gate Pauli noise
     - ``set_qubit_noise``, ``set_depolarizing``, ``set_dephasing``, ``set_bit_flip``, ``set_all_depolarizing``, ``set_all_dephasing``, ``compute_damping``
   * - 1Q / 2Q gate-specific noise
     - ``set_1q_gate_depolarizing``, ``set_all_1q_gate_depolarizing``, ``set_2q_gate_depolarizing``, ``set_all_2q_gate_depolarizing``, ``set_2q_depolarizing``, ``set_t1_2q``, ``set_t1_2q_from_time``
   * - Coherent errors
     - ``set_coherent_rotation``, ``set_coherent_depolarizing``, ``set_coherent_dephasing``, ``set_coherent_bit_flip``, ``set_all_coherent_depolarizing``, ``set_all_coherent_dephasing``, ``set_coherent_strength``
   * - Relaxation & CPTP channels
     - ``set_t1``, ``set_all_t1``, ``set_t1_from_time``, ``set_phase_damping``, ``set_phase_damping_from_time``, ``set_generalized_amplitude_damping``, ``set_thermal_relaxation``, ``set_thermal_relaxation_2q``, ``set_correlated_phase_flip``, ``set_kraus_channel``
   * - Correlated, idle, crosstalk & readout
     - ``set_correlated_ou``, ``set_all_correlated_ou``, ``set_correlated_ou_band``, ``set_multi_correlated_ou``, ``set_all_multi_correlated_ou``, ``set_1_over_f_noise``, ``set_correlated_ar1``, ``set_all_correlated_from_power``, ``set_idle_noise``, ``set_crosstalk``, ``set_readout_error``, ``set_readout_error_symmetric``, ``set_all_readout_error``

Reference
---------

.. currentmodule:: maestro

.. autoclass:: NoiseModel
   :inherited-members:

.. autoclass:: QuantumChannel

.. autofunction:: noisy_estimate
.. autofunction:: noisy_estimate_montecarlo
.. autofunction:: noisy_execute
.. autofunction:: coherent_estimate
.. autofunction:: coherent_execute
.. autofunction:: full_noise_estimate
.. autofunction:: full_noise_execute
.. autofunction:: noisy_fidelity
.. autofunction:: noisy_prob
.. autofunction:: compile_reference_sampler
.. autoclass:: ReferenceFrameSampler
   :members:
.. autoclass:: ExtendedFrameSampler
   :members:
