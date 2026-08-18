from rag_backend import ask_college_assistant


def test_attendance_answer_is_grounded():
    result = ask_college_assistant(
        "What attendance must students maintain?"
    )

    assert result["supported"] is True
    assert "75" in result["answer"]
    assert result["citations"]


def test_private_phone_question_is_refused():
    result = ask_college_assistant(
        "What is the principal's private phone number?"
    )

    assert result["supported"] is False
    assert result["citations"] == []