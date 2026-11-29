Low-level simulator control
===========================

Direct access to simulator handles and the QASM parser. Most code should use
:class:`~maestro.circuits.QuantumCircuit` and the functions in
:doc:`execution` instead.

``Simulator`` method overview
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Category
     - Methods
   * - Lifecycle & configuration
     - ``AllocateQubits``, ``GetNumberOfQubits``, ``InitializeSimulator``, ``ResetSimulator``, ``ClearSimulator``, ``FlushSimulator``, ``ConfigureSimulator``, ``GetConfiguration``, ``set_seed``, ``SetMultithreading``, ``GetGateFusionStatistics``
   * - State, probabilities & shots
     - ``Amplitude``, ``Probability``, ``probability_bits``, ``Probabilities``, ``AllProbabilities``, ``MarginalProbabilities``, ``GetStateVector`` / ``get_statevector``, ``Measure``, ``MeasureMany``, ``MeasureNoCollapse``, ``SampleCounts``, ``SampleCountsMany``, ``ApplyReset``
   * - Expectation values
     - ``ExpectationValues`` / ``expectation_values``, ``expectation_value_complex``, ``ExpectationValuesComplex``, ``ExpectationValueOperators``, ``apply_operator``
   * - Density matrix & MPS diagnostics
     - ``get_density_matrix``, ``density_matrix_element_bits``, ``partial_trace``, ``density_matrix_trace``, ``density_matrix_purity``, ``density_matrix_trace_of_square``, ``density_matrix_overlap``, ``density_matrix_hermiticity_residual``, ``is_density_matrix_hermitian``, ``fidelity_with_statevector``, ``restore_density_matrix_trace``, ``hermitize_density_matrix``, ``trim``, ``recanonicalize``
   * - Gates, channels & snapshots
     - ``ApplyX`` .. ``ApplyCU``, ``ApplyCCX``, ``ApplySwap``, ``ApplyCSwap``, ``ApplyGenericOneQubitGate``, ``ApplyGenericTwoQubitGate``, ``ApplyGenericThreeQubitGate``, ``ApplyQuantumChannel`` / ``apply_channel``, ``SaveState``, ``RestoreState``

Reference
---------

.. currentmodule:: maestro

.. autoclass:: Maestro
.. autoclass:: Simulator
.. autoclass:: GateFusionStatistics
.. autoclass:: QasmToCirc
