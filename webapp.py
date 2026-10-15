import streamlit as st #For the webapp

import torch # Using pytorch models

from autoattack import AutoAttack # Our various attack libraries 
import art.attacks
import foolbox
import cleverhans

import json
import os

st.set_page_config(layout="wide")

# Open up the save file
savePath = os.path.join("data",  "save.json")


if "saveData" not in st.session_state:
    try: # Opens the last saved setup.
        with open(savePath, "r", encoding="utf-8") as file:
            st.session_state.saveData = json.load(file)
    except (json.JSONDecodeError, ValueError):
        st.session_state.saveData = {"attacks": []}
        st.toast(f"Error reading the save file...", icon='😬', duration=2)

attacks = st.session_state.saveData["attacks"]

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

    if st.button("Submit") and library and attackName:
        attacks.append({
            "attackID": max((attack.get("attackID", -1) for attack in attacks), default=-1) + 1,
            "attackLib": library,
            "attackName": attackName,
            "attackParams": {}
        })
        st.rerun()

st.title("Adversarial Attack Configurator")
with st.container(horizontal=True):
    # Attack Configs
    attackDisplay = st.container(height=500, border=False)
    with attackDisplay:
        if(len(attacks) > 0):
            attacksDisplay = st.columns(len(attacks), border=True)
            for col, attackInfo in zip(attacksDisplay, attacks):
                col.write(f"**Library**: {attackInfo['attackLib']}")
                col.write(f"**Attack Name**: {attackInfo['attackName']}")
                col.write(f"Attack info and parameters will go here")
                if col.button(f":red[Delete Attack]", key=f"delete_{attackInfo['attackID']}"):
                    attacks[:] = [
                        attack for attack in attacks
                        if attack["attackID"] != attackInfo["attackID"]
                    ]
                    st.rerun()
        else:
            st.text(f"You haven't added any attacks yet!") #For when there's nothing

    # Results will go here and some nice graphs :)
    with st.container(border=True, height=500):
        st.text(f"Results and graphs will go here from the models after it's run!")

with st.sidebar:
    st.header("Adversarial Attack Configurator")
    st.text("This is a work in progress, but you can add attacks and save them to a file!")
    if st.button("Select Pytorch Model"): # Will let them add a model
       st.toast(":red[WIP, not added yet!]", icon='😬', duration=2)
    if st.button("Select Image Dataset"): # Will let them import a dataset
        st.toast(":red[WIP, not added yet!]", icon='😬', duration=2)
    if st.button("Add Attack"):
        addAttack()
    if(len(attacks) > 0):
        if st.button(":blue[Run Attacks]"):
            st.toast(":red[WIP, not added yet!]", icon='😬', duration=2)
    if st.button(":green[Save Attacks]"):
        with open(savePath, "w", encoding="utf-8") as f:
            json.dump(st.session_state.saveData, f, indent=4)
        st.toast(":green[Saved to file!]", icon='👍', duration=2)