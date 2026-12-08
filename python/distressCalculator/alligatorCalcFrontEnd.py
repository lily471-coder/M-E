#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Alligator cracking front-end
Wrapper of alligatorCracking.py

MATLAB equivalent:
alligatorCalcFrontEnd.m
"""


import numpy as np

from alligatorCracking import alligator_cracking



def alligator_calc_front_end(

        k,

        MLE_strain,

        axle_passes,

        z,

        HMA_layer_depth,

        E_dyn,

        HMA_properties,

        previous_damage=None,

        run_verbose=False

):


    # ==================================================
    # 1. Bottom-up fatigue cracking calculation
    # ==================================================

    (
        alligator_Ni,

        alligator_damage

    ) = alligator_cracking(

        MLE_strain=

            MLE_strain,


        axle_passes=

            axle_passes,


        z=z,


        HMA_layer_depth=

            HMA_layer_depth,


        E_dyn=

            E_dyn,


        HMA_properties=

            HMA_properties

    )



    # ==================================================
    # 2. Damage accumulation
    # ==================================================

    if previous_damage is not None:

        damage = (
            previous_damage
            +
            alligator_damage.flatten()
        )

    else:

        damage = (
            alligator_damage.flatten()
        )



    # ==================================================
    # 3. Convert damage to cracking percentage
    # ==================================================

    # MEPDG:
    # damage ratio -> area percentage

    crack_percent = (
        np.minimum(
            damage * 100,
            100
        )
    )


    if run_verbose:

        print(
            "Alligator cracking:",
            crack_percent
        )



    return crack_percent