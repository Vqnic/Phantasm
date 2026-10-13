import streamlit as st #For the webapp

import torch # Using pytorch models

from autoattack import AutoAttack # Our various attack libraries 
import art.attacks
import foolbox
import cleverhans

import json
import os


# Open up the save file
savePath = os.path.join("data",  "save.json")

if "attacks" not in st.session_state:
    try: # Opens the last saved setup.
        with open(savePath, "r", encoding="utf-8") as file:
            st.session_state.attacks = json.load(file)
    except json.JSONDecodeError:
        st.session_state.attacks = []
        st.toast(f"Error reading the save file...", icon='😬', duration=2)

attacks = st.session_state.attacks


# Controls 
importControls = st.container(horizontal=True)
with importControls:
    # Save Button
    if st.button("Select Pytorch Model"): # Will let them add a model
        st.toast(":red[WIP, not added yet!]", icon='😬', duration=2)
    if st.button("Select Image Dataset"): # Will let them import a dataset
        st.toast(":red[WIP, not added yet!]", icon='😬', duration=2)

# Attack Config (huge wip, I was just testing out the dialog)
@st.dialog("Add an attack!")
def addAttack():
    st.write(f"Enter attack info here")
    library = st.selectbox(
        "Attack Library",
        ("CleverHans", "AutoAttack", "Foolbox", "ART"),
        index=None,
        placeholder="Specify attack library"
    )

    libraryOptions = () # Specific options for the attack depending on what they selected. 
    match(library):
        case "CleverHans":
            libraryOptions = ("example attack", "example attack") # Attacks offered by cleverhans
        case "AutoAttack":
            libraryOptions = ("example attack", "example attack") # Attacks offered by autoattack
        case "Foolbox":
            libraryOptions = ("example attack", "example attack") # Attacks offered by foolbox
        case "ART":
            libraryOptions = ("example attack", "example attack") # Attacks offered by ART

    if library : # Only let them actually pick this out if they already specified the library
        attackName = st.selectbox(
            "Attack Name",
            libraryOptions,
            index=None,
            placeholder="Specify attack name"
        )

    # TODO: I will add parameters specific for the attacks.

    if st.button("Submit"):
        st.session_state.attacks.append({
            "attackID": len(st.session_state.attacks) + 1,
            "attackLib": library,
            "attackName": attackName
        })
        st.rerun()

# Attack Configs
attackDisplay = st.container(border=True)
with attackDisplay:
    attackControls = st.container(horizontal=True)
    with attackControls:
        if st.button("Save Attacks"):
            with open(savePath, "w", encoding="utf-8") as f:
                json.dump(attacks, f, indent=4)
            st.toast(":green[Saved to file!]", icon='👍', duration=2)
        if st.button("Add Attack"):
            addAttack()
            # st.toast(":red[WIP, not added yet!]", icon='😬', duration=2)
    if(len(attacks) > 0):
        if attackControls.button("Run Attacks"):
            st.toast(":red[WIP, not added yet!]", icon='😬', duration=2)

        with st.container():    
            attacksDisplay = st.columns(len(attacks), border=True)
            for col, attackInfo in zip(attacksDisplay, attacks):
                col.header(f"{attackInfo['attackLib']} - {attackInfo['attackName']}")
                col.write(f"Attack info and parameters will go here")
                if col.button(f"Delete Attack", key=f"delete_{attackInfo['attackID']}"):
                    attacks[:] = [
                        attack for attack in attacks
                        if attack["attackID"] != attackInfo["attackID"]
                    ]
                    st.rerun()
    else:
        st.text(f"You haven't added any attacks yet!") #For when there's nothing

# Results will go here and some nice graphs :)
with st.container(border=True):
    st.text(f"Results and graphs will go here from the models after it s run!")