Circuits
========

Method overview
---------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Category
     - Methods
   * - Single-qubit gates
     - ``x``, ``y``, ``z``, ``h``, ``s``, ``sdg``, ``t``, ``tdg``, ``sx``, ``sxdg``, ``k``, ``p``, ``rx``, ``ry``, ``rz``, ``u``, ``delay``
   * - Two- and three-qubit gates
     - ``cx``, ``cy``, ``cz``, ``ch``, ``csx``, ``csxdg``, ``swap``, ``cp``, ``crx``, ``cry``, ``crz``, ``cu``, ``ccx``, ``cswap``
   * - Measurement, reset & channels
     - ``measure``, ``measure_all``, ``reset``, ``reset_qubits``, ``pauli_channel``, ``channel``, ``remove_end_measurements``
   * - Noiseless execution & queries
     - ``execute``, ``estimate``, ``get_statevector``, ``prob``, ``mirror_fidelity``, ``inner_product``
   * - Noisy execution & queries
     - ``noisy_execute``, ``noisy_estimate``, ``noisy_estimate_montecarlo``, ``coherent_execute``, ``coherent_estimate``, ``full_noise_execute``, ``full_noise_estimate``, ``noisy_fidelity``, ``noisy_prob``

See :doc:`/user-guide/conventions` for exact gate matrix definitions and qubit
ordering.

Reference
---------

.. currentmodule:: maestro.circuits

.. autoclass:: QuantumCircuit
