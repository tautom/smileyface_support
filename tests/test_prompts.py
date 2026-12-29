"""Unit tests for prompt builders."""

from src.prompts import confirmation_check_prompt, contact_check_prompt, synthesizer_prompt


def test_contact_check_prompt_includes_the_employee_reply():
    prompt = contact_check_prompt("Emp1002 test@test.com laptop will not boot")

    assert "Emp1002" in prompt
    assert "laptop will not boot" in prompt


def test_confirmation_check_prompt_includes_the_employee_reply():
    prompt = confirmation_check_prompt("yes, please open a ticket")

    assert "yes, please open a ticket" in prompt
    assert "confirmed is true" in prompt


def test_synthesizer_prompt_includes_the_query_and_agent_replies():
    prompt = synthesizer_prompt(
        "How do I fix Wi-Fi and what is the leave policy?",
        "IT: reconnect to the office network.\nHR: employees receive 20 days.",
    )

    assert "How do I fix Wi-Fi and what is the leave policy?" in prompt
    assert "employees receive 20 days." in prompt
