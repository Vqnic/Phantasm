import streamlit as st

from src.ui import state


@st.dialog("Add an attack!")
def addAttack():
    st.write(f"Enter attack info here! Be sure to give a descriptive display name.")
    
    displayName = ""
    col1, col2 = st.columns(2)
    
    with col1:
        displayName = st.text_input(
            "Display Name",
            max_chars=15,
            placeholder="e.g., My Attack"
        )
    
    with col2:
        library = st.selectbox(
            "Attack Library",
            ("CleverHans", "Foolbox", "ART"),
            index=None,
            placeholder="Specify attack library"
        )

    libraryOptions = () # Specific options for the attack depending on what they selected. 
    match(library):
        case "CleverHans":
            libraryOptions = ("FGSM", "PGD", "L2FGM", "L2PGD", "BIM") # Attacks offered by cleverhans
        #case "AutoAttack":
        #    libraryOptions = ("example attack", "example attack") # Attacks offered by autoattack
        case "Foolbox":
            libraryOptions = ("FGSM", "LinfPGD", "LinfDeepFool", "L2PGD", "BoundaryAttack") # Attacks offered by foolbox
        case "ART":
            libraryOptions = ("FGSM", "PGD", "APGD", "LinfSquareAttack", "CarliniL2", "DeepFool") # Attacks offered by ART

    attackName = None
    if library : # Only let them actually pick this out if they already specified the library
        attackName = st.selectbox(
            "Attack Name",
            libraryOptions,
            index=None,
            placeholder="Specify attack name"
        )

    attackParams = {}
    if attackName == "FGSM":
        epsilon = st.number_input(
            "Epsilon",
            min_value=0.0001,
            max_value=1.0,
            value=0.03,
            step=0.001,
            format="%.4f",
            help="Maximum perturbation magnitude for FGSM."
        )
        attackParams["epsilon"] = float(epsilon)
    elif attackName in ("PGD", "LinfPGD"):
        epsilon = st.number_input(
            "Epsilon",
            min_value=0.0001,
            max_value=1.0,
            value=0.03,
            step=0.001,
            format="%.4f",
            help="Maximum perturbation magnitude for PGD."
        )
        stepSize = st.number_input(
            "Step Size",
            min_value=0.0001,
            max_value=1.0,
            value=0.01,
            step=0.001,
            format="%.4f",
            help="Step size used in each PGD iteration."
        )
        iterations = st.number_input(
            "Iterations",
            min_value=1,
            max_value=1000,
            value=40,
            step=1,
            help="Number of PGD optimization steps."
        )
        randomStart = st.toggle(
            "Random Start",
            value=True,
            help="Start from a random point inside the epsilon ball. Turn off for deterministic results. Note: If a project seed is set, this will be deterministic (not truly random)."
        )
        if stepSize > epsilon:
            st.warning("Step Size is larger than Epsilon. Consider using a smaller Step Size.")
        attackParams.update({
            "epsilon": float(epsilon),
            "stepSize": float(stepSize),
            "iterations": int(iterations),
            "randomStart": bool(randomStart),
        })
    elif attackName == "LinfDeepFool":
        epsilon = st.number_input(
            "Epsilon",
            min_value=0.0001,
            max_value=1.0,
            value=0.03,
            step=0.001,
            format="%.4f",
            help="L-inf perturbation budget used by Foolbox LinfDeepFool."
        )
        steps = st.number_input(
            "Steps",
            min_value=1,
            max_value=1000,
            value=50,
            step=1,
            help="Maximum number of DeepFool refinement steps."
        )
        candidates = st.number_input(
            "Candidates",
            min_value=1,
            max_value=1000,
            value=10,
            step=1,
            help="Number of candidate classes considered per step."
        )
        overshoot = st.number_input(
            "Overshoot",
            min_value=0.0,
            max_value=1.0,
            value=0.02,
            step=0.001,
            format="%.4f",
            help="DeepFool overshoot factor."
        )
        attackParams.update({
            "epsilon": float(epsilon),
            "steps": int(steps),
            "candidates": int(candidates),
            "overshoot": float(overshoot),
        })
    elif attackName == "L2PGD":
        epsilon = st.number_input(
            "Epsilon (L2 Budget)",
            min_value=0.0001,
            max_value=10.0,
            value=0.03,
            step=0.001,
            format="%.4f",
            help="L2 perturbation budget for Foolbox L2 PGD."
        )
        stepSize = st.number_input(
            "Step Size",
            min_value=0.0001,
            max_value=1.0,
            value=0.01,
            step=0.001,
            format="%.4f",
            help="Absolute L2 step size used in each iteration."
        )
        iterations = st.number_input(
            "Iterations",
            min_value=1,
            max_value=1000,
            value=40,
            step=1,
            help="Number of L2 PGD optimization steps."
        )
        randomStart = st.toggle(
            "Random Start",
            value=True,
            help="Start from a random point inside the L2 ball. If a project seed is set, this will be deterministic (not truly random)."
        )
        attackParams.update({
            "epsilon": float(epsilon),
            "stepSize": float(stepSize),
            "iterations": int(iterations),
            "randomStart": bool(randomStart),
        })
    elif attackName == "L2FGM":
        epsilon = st.number_input(
            "Epsilon (L2 Budget)",
            min_value=0.0001,
            max_value=10.0,
            value=1.0,
            step=0.001,
            format="%.4f",
            help="L2 perturbation budget for CleverHans L2 Fast Gradient Method."
        )
        attackParams["epsilon"] = float(epsilon)
    elif attackName == "BIM":
        epsilon = st.number_input(
            "Epsilon (L-inf Budget)",
            min_value=0.0001,
            max_value=1.0,
            value=0.03,
            step=0.001,
            format="%.4f",
            help="L-infinity perturbation budget for Basic Iterative Method."
        )
        stepSize = st.number_input(
            "Step Size",
            min_value=0.0001,
            max_value=1.0,
            value=0.005,
            step=0.001,
            format="%.4f",
            help="Step size used in each BIM iteration."
        )
        iterations = st.number_input(
            "Iterations",
            min_value=1,
            max_value=1000,
            value=10,
            step=1,
            help="Number of BIM optimization steps (random init disabled)."
        )
        if stepSize > epsilon:
            st.warning("Step Size is larger than Epsilon. Consider using a smaller Step Size.")
        attackParams.update({
            "epsilon": float(epsilon),
            "stepSize": float(stepSize),
            "iterations": int(iterations),
        })
    elif attackName == "BoundaryAttack":
        epsilon = st.number_input(
            "Epsilon",
            min_value=0.0001,
            max_value=1.0,
            value=0.03,
            step=0.001,
            format="%.4f",
            help="L-inf budget used when evaluating Boundary Attack outputs."
        )
        steps = st.number_input(
            "Steps",
            min_value=1,
            max_value=100000,
            value=50,
            step=1,
            help="Number of Boundary Attack optimization steps."
        )
        sphericalStep = st.number_input(
            "Spherical Step",
            min_value=0.000001,
            max_value=1.0,
            value=0.01,
            step=0.001,
            format="%.6f",
            help="Step size for orthogonal boundary exploration."
        )
        sourceStep = st.number_input(
            "Source Step",
            min_value=0.000001,
            max_value=1.0,
            value=0.01,
            step=0.001,
            format="%.6f",
            help="Step size toward the source sample."
        )
        sourceStepConvergence = st.number_input(
            "Source Step Convergence",
            min_value=0.000000001,
            max_value=0.01,
            value=0.0000001,
            step=0.0000001,
            format="%.9f",
            help="Convergence threshold for reducing source step."
        )
        stepAdaptation = st.number_input(
            "Step Adaptation",
            min_value=1.0,
            max_value=10.0,
            value=1.5,
            step=0.1,
            format="%.2f",
            help="Multiplicative adaptation factor for boundary/source steps."
        )
        initDirections = st.number_input(
            "Initialization Directions",
            min_value=1,
            max_value=10000,
            value=25,
            step=1,
            help="Directions sampled by blended-noise initialization attack."
        )
        initSteps = st.number_input(
            "Initialization Steps",
            min_value=1,
            max_value=10000,
            value=25,
            step=1,
            help="Binary/linear search steps used to find initial adversarials."
        )
        attackParams.update({
            "epsilon": float(epsilon),
            "steps": int(steps),
            "sphericalStep": float(sphericalStep),
            "sourceStep": float(sourceStep),
            "sourceStepConvergence": float(sourceStepConvergence),
            "stepAdaptation": float(stepAdaptation),
            "initDirections": int(initDirections),
            "initSteps": int(initSteps),
        })
    elif attackName == "APGD":
        epsilon = st.number_input(
            "Epsilon",
            min_value=0.0001,
            max_value=1.0,
            value=0.03,
            step=0.001,
            format="%.4f",
            help="Maximum perturbation magnitude for Auto-PGD."
        )
        stepSize = st.number_input(
            "Step Size",
            min_value=0.0001,
            max_value=1.0,
            value=0.01,
            step=0.001,
            format="%.4f",
            help="Step size used in each Auto-PGD iteration."
        )
        iterations = st.number_input(
            "Iterations",
            min_value=1,
            max_value=1000,
            value=40,
            step=1,
            help="Number of Auto-PGD optimization steps."
        )
        randomStart = st.toggle(
            "Random Start",
            value=True,
            help="Use random initialization for Auto-PGD. If a project seed is set, this will be deterministic (not truly random)."
        )
        if stepSize > epsilon:
            st.warning("Step Size is larger than Epsilon. Consider using a smaller Step Size.")
        attackParams.update({
            "epsilon": float(epsilon),
            "stepSize": float(stepSize),
            "iterations": int(iterations),
            "randomStart": bool(randomStart),
        })
    elif attackName == "LinfSquareAttack":
        epsilon = st.number_input(
            "Epsilon",
            min_value=0.0001,
            max_value=1.0,
            value=0.03,
            step=0.001,
            format="%.4f",
            help="Maximum perturbation magnitude for Square Attack (L-inf)."
        )
        maxIterations = st.number_input(
            "Max Iterations",
            min_value=1,
            max_value=10000,
            value=100,
            step=1,
            help="Maximum number of optimization iterations."
        )
        pInit = st.number_input(
            "Initial p",
            min_value=0.0001,
            max_value=1.0,
            value=0.8,
            step=0.01,
            format="%.4f",
            help="Initial fraction of pixels to perturb."
        )
        restarts = st.number_input(
            "Restarts",
            min_value=1,
            max_value=50,
            value=1,
            step=1,
            help="Number of random restarts."
        )
        attackParams.update({
            "epsilon": float(epsilon),
            "maxIterations": int(maxIterations),
            "pInit": float(pInit),
            "restarts": int(restarts),
        })
    elif attackName == "CarliniL2":
        confidence = st.number_input(
            "Confidence",
            min_value=0.0,
            max_value=100.0,
            value=0.0,
            step=0.1,
            format="%.2f",
            help="Confidence margin for the C&W L2 objective."
        )
        learningRate = st.number_input(
            "Learning Rate",
            min_value=0.00001,
            max_value=1.0,
            value=0.01,
            step=0.001,
            format="%.5f",
            help="Optimizer learning rate for C&W L2."
        )
        maxIterations = st.number_input(
            "Max Iterations",
            min_value=1,
            max_value=10000,
            value=10,
            step=1,
            help="Maximum number of optimization iterations."
        )
        binarySearchSteps = st.number_input(
            "Binary Search Steps",
            min_value=1,
            max_value=100,
            value=10,
            step=1,
            help="Number of binary search steps for constant tuning."
        )
        initialConst = st.number_input(
            "Initial Constant",
            min_value=0.000001,
            max_value=100.0,
            value=0.01,
            step=0.001,
            format="%.6f",
            help="Initial trade-off constant for C&W L2 optimization."
        )
        attackParams.update({
            "confidence": float(confidence),
            "learningRate": float(learningRate),
            "maxIterations": int(maxIterations),
            "binarySearchSteps": int(binarySearchSteps),
            "initialConst": float(initialConst),
        })
    elif attackName == "DeepFool":
        maxIterations = st.number_input(
            "Max Iterations",
            min_value=1,
            max_value=1000,
            value=100,
            step=1,
            help="Maximum number of iterations for DeepFool optimization."
        )
        epsilon = st.number_input(
            "Epsilon",
            min_value=1e-8,
            max_value=0.1,
            value=1e-6,
            step=1e-7,
            format="%.8f",
            help="Small value used for gradient computation."
        )
        nbGrads = st.number_input(
            "Number of Gradients",
            min_value=1,
            max_value=100,
            value=10,
            step=1,
            help="Number of class gradients to use for attack."
        )
        attackParams.update({
            "maxIterations": int(maxIterations),
            "epsilon": float(epsilon),
            "nbGrads": int(nbGrads),
        })

    if st.button("Submit") and library and attackName:
        # Validate displayName: alphanumeric only, max 15 chars
        if displayName and not displayName.replace(" ", "").isalnum():
            st.error("Display Name must contain only alphanumeric characters and spaces.")
        else:
            try:
                state.getProject().addAttack(library, attackName, attackParams, displayName if displayName else None)
            except ValueError as error:
                st.error(str(error))
            else:
                st.rerun()
