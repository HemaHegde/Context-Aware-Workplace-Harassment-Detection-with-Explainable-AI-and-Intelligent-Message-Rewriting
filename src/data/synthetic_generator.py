"""
Synthetic Workplace Data Generator.

Generates curated synthetic examples for workplace-specific harassment
categories that are underrepresented in public datasets:
- Passive-aggressive messages
- Workplace sarcasm
- Emoji-based harassment
- Subtle/implicit harassment
- Neutral professional messages (for balance)
"""

import pandas as pd
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SYNTHETIC_DATA_PATH, SYNTHETIC_DATA_DIR


# ============================================================
# PASSIVE-AGGRESSIVE EXAMPLES
# ============================================================
PASSIVE_AGGRESSIVE_MESSAGES = [
    "Per my last email, I already explained this in detail.",
    "As I mentioned before, the deadline was yesterday.",
    "I'm not sure how else to explain this, but let me try again.",
    "Going forward, please make sure to actually read the instructions.",
    "Thanks for finally getting back to me on this.",
    "Not sure if you missed my previous three messages about this.",
    "I'll just go ahead and do it myself since it clearly needs to be done right.",
    "I hope this email finds you well, since my last five clearly didn't.",
    "Just a friendly reminder that this was due last week.",
    "I'm copying your manager so we can all be on the same page going forward.",
    "As per the policy that everyone else seems to follow without issues.",
    "I'll wait for your response, again.",
    "Since apparently I need to spell this out more clearly.",
    "I wanted to follow up for the fourth time on this matter.",
    "Let me know when you have a chance to prioritize this, whenever that may be.",
    "Interesting approach, but let me share how we usually do things here.",
    "I appreciate your enthusiasm, but maybe check with someone more experienced first.",
    "Must be nice to have such a flexible schedule.",
    "I see you found time for that, but not for the project deadline.",
    "So glad you could join us today, we started an hour ago.",
    "Great question, I believe we covered that in the training you attended.",
    "Thanks for your input, I'll be sure to file that appropriately.",
    "I'm sure you have your reasons for doing it that way.",
    "Oh, were you working from home again? Hard to tell.",
    "Thanks for the update, even though I didn't ask for one.",
    "I'll handle the important parts, you can focus on the rest.",
    "I'm amazed you managed to finish something on time for once.",
    "Sure, let's try it your way, it'll be interesting to see what happens.",
    "No worries, I'll just redo the entire thing myself tonight.",
    "I noticed you left early again, must be tough working such long hours.",
    "Great, another meeting that definitely needed to happen.",
    "I'll try to explain this in simpler terms.",
    "Some of us actually prepared for this presentation.",
    "That's certainly one way to interpret the requirements.",
    "Let me know when you've caught up with where the rest of us are.",
    "I would have included you in the decision, but we needed it done quickly.",
    "Your attention to detail is certainly unique.",
    "I appreciate you sharing your thoughts, such as they are.",
    "Feel free to take your time, it's not like we have a deadline or anything.",
    "Oh, you're still working on that? I finished mine two days ago.",
    "I didn't realize we had different definitions of urgent.",
    "Maybe next time you could try running your ideas by someone before presenting them.",
    "How refreshing to hear a completely new perspective on something we settled weeks ago.",
    "I'll just stay late again to make sure everything is actually correct.",
    "Thanks for volunteering me for that without asking.",
    "I see you've been keeping yourself busy with something.",
    "Your confidence is admirable given the circumstances.",
    "Please don't let me interrupt whatever it is you're doing.",
    "I'm sure everyone appreciates your very thorough approach to time management.",
    "Well, at least you tried.",
]

# ============================================================
# WORKPLACE SARCASM EXAMPLES
# ============================================================
SARCASM_MESSAGES = [
    "Oh wonderful, another policy change, just what we needed.",
    "What a surprise that the project is behind schedule again.",
    "I just love working weekends, said no one ever.",
    "Sure, because more meetings always solve the problem.",
    "Thanks for the constructive feedback of telling me everything is wrong.",
    "Great, another reorg, that always fixes everything.",
    "Wow, you really outdid yourself with that one-line email.",
    "Nothing like a 5pm Friday email to start the weekend right.",
    "I'm shocked, truly shocked that this wasn't communicated properly.",
    "What an innovative idea, I think we tried that three times already.",
    "Yes, please schedule another sync about the sync meeting.",
    "Brilliant, let's definitely add more processes to fix the process problem.",
    "How exciting that we get to redo the entire project from scratch.",
    "Thank goodness we have another status update meeting about status updates.",
    "What a great time to announce mandatory overtime.",
    "Oh sure, I'd love to hear more about how we should do more with less.",
    "Fantastic, another motivational email that really changes everything.",
    "Well that escalation certainly helped, didn't it.",
    "How kind of you to take credit for the team's work.",
    "Great plan, I especially love the part where it ignores all the data.",
    "Oh perfect, another deadline that was set without consulting the team.",
    "What a great use of everyone's time this meeting was.",
    "Sure, let's pivot again, the seventh time's the charm.",
    "I'm thrilled to learn about my new responsibilities with no pay increase.",
    "Wow, who could have predicted that the rushed project would have issues.",
    "Thank you for explaining my own job to me, very helpful.",
    "Nothing motivates quite like being micromanaged.",
    "Oh look, another email marked urgent that absolutely isn't.",
    "What an amazing opportunity to work through lunch again.",
    "I really appreciate being volunteered for the weekend shift.",
    "Sure, let's have a brainstorming session where only one person talks.",
    "How generous of you to share the blame with the whole team.",
    "Wonderful, the system crashed again right before the demo.",
    "I'm sure this last-minute change won't cause any problems at all.",
    "Thanks for the feedback that came three weeks after the deadline.",
    "Oh great, we're using that vendor again, that went so well last time.",
    "What a lovely surprise to find out about the new requirements today.",
    "I'm absolutely delighted to learn we need to start over.",
    "Sure, let's schedule a four-hour meeting to discuss why we're behind.",
    "How wonderful that the goalposts moved again.",
    "Great news that the budget was cut but the deliverables stayed the same.",
    "Thanks for CCing the entire company on that reply.",
    "What a perfect time to bring up something from six months ago.",
    "Oh sure, blame it on the intern, classic move.",
    "I love how we always learn about changes from the company newsletter.",
    "Fantastic, let's add more columns to the spreadsheet, that'll fix everything.",
    "How delightful that we get to present without any preparation time.",
    "Sure, tell me again how this is a learning opportunity.",
    "Great, more mandatory fun activities during crunch time.",
    "Nothing says team building like forced socialization after hours.",
]

# ============================================================
# EMOJI-BASED HARASSMENT EXAMPLES
# ============================================================
EMOJI_HARASSMENT_MESSAGES = [
    "Nice presentation 🤡🤡🤡",
    "Great job on the project 💩",
    "Congrats on the promotion 🐍🐍",
    "Sure you deserve that raise 😂😂😂",
    "What a leader you are 🤡",
    "Your ideas are so valuable 🗑️",
    "Love your work ethic 🐌🐌🐌",
    "You're really killing it 👎👎👎",
    "Amazing contribution today 😴😴",
    "What a professional you are 🤮",
    "Your code review was great 🤦‍♂️🤦‍♂️🤦‍♂️",
    "Thanks for the help 🙄🙄🙄",
    "Best team player ever 🐀",
    "So hardworking 💤💤💤",
    "Love how you handled that client 🤡💀",
    "You really showed everyone today 😬😬",
    "Such a great mentor 🤥🤥",
    "We're so lucky to have you 👻",
    "Your design skills are amazing 🤢",
    "Thanks for staying late 🏃‍♂️💨",
    "Nice effort on the report 😏🗑️",
    "Way to step up as team lead 🦥",
    "Another stellar performance 🤡🎪",
    "Your presentation skills are something else 😂💀",
    "Real leadership material 🧟",
    "Thanks for attending the meeting 📵",
    "Impressive work today 👀🙄",
    "You're a real asset to the team 🤮🤮",
    "Great communication as always 🤐🤐",
    "Wonderful attitude today 💩💩💩",
    "Such a team player 🐍",
    "Your expertise really shows 🤡🤡",
    "Thanks for your valuable input 🗑️🗑️",
    "Best employee of the month material 😂😂",
    "Your commitment is inspiring 🐌💤",
    "Loved your solution to the problem 🤦🤦🤦",
    "Real professional behavior today 🎪🤡",
    "Thanks for meeting the deadline 🐢🐢",
    "Your feedback was so helpful 🙄💀",
    "We should all follow your example 😬😬😬",
]

# ============================================================
# SUBTLE/IMPLICIT HARASSMENT EXAMPLES
# ============================================================
SUBTLE_HARASSMENT_MESSAGES = [
    "I'm surprised you got promoted, honestly.",
    "You're pretty smart for someone from your background.",
    "I didn't expect someone like you to handle this so well.",
    "Are you sure you're qualified for this project?",
    "Maybe you should let someone more experienced handle this.",
    "I keep forgetting you're actually on the senior team.",
    "You don't really look like a tech person, but good for you.",
    "That's a surprisingly good idea coming from your department.",
    "I'm impressed you managed to keep up with everyone else.",
    "You should smile more, it would help in meetings.",
    "Don't worry your pretty little head about the technical details.",
    "Maybe this role is just a bit too much for you right now.",
    "You must have had some help getting to where you are.",
    "I wouldn't expect you to understand this level of complexity.",
    "Some people are just better suited for support roles.",
    "It's cute that you think you can lead this project.",
    "You're doing well, considering your lack of experience.",
    "Maybe stick to what you know best instead of reaching too high.",
    "I'm not sure you have the personality for client-facing work.",
    "You should probably let someone else speak in the next meeting.",
    "Are you sure you don't need help with that? It seems complicated for you.",
    "I always forget you went to that school, you seem smarter than that.",
    "I wouldn't have guessed you could write code like that.",
    "Wow, you actually understand the financial model? Impressive.",
    "Maybe double-check your work, just to be safe, given your track record.",
    "You know, not everyone is cut out for management.",
    "Some people just aren't natural leaders, and that's okay.",
    "Have you considered moving to a less demanding role?",
    "That's ambitious for someone at your level.",
    "You're very articulate for someone in your position.",
    "I'm sure you got this position on your own merit, right?",
    "Don't take this the wrong way, but maybe ask for mentoring.",
    "You might want to dress more professionally if you want to be taken seriously.",
    "People from your generation just don't understand how things work.",
    "You're doing okay, but honestly I expected more from this team.",
    "I'm just saying, your type usually struggles with these assignments.",
    "No offense, but I think this task requires a different skill set than yours.",
    "I'm not being mean, I'm just being honest about your capabilities.",
    "Some people are better at execution and some at thinking, and that's fine.",
    "I'd be careful about being too assertive in meetings if I were you.",
]

# ============================================================
# NEUTRAL PROFESSIONAL EXAMPLES
# ============================================================
NEUTRAL_MESSAGES = [
    "Could we schedule a meeting to discuss the Q3 report?",
    "I've attached the updated project timeline for your review.",
    "Thank you for your feedback on the proposal, I'll incorporate the changes.",
    "The team standup is at 10am in the main conference room.",
    "Please find the meeting notes from today's session attached.",
    "I'd like to set up a one-on-one to discuss your career goals.",
    "The deployment went smoothly, all tests are passing.",
    "Can you review the pull request when you get a chance?",
    "I'll be out of office tomorrow, please reach out to Sarah for urgent items.",
    "Great presentation today, the client seemed very pleased.",
    "Let's plan a team lunch next week to celebrate the milestone.",
    "I've updated the documentation based on the recent changes.",
    "Would you be available for a quick call this afternoon?",
    "Thank you for staying late to help resolve the issue.",
    "The quarterly review meeting has been moved to Thursday.",
    "Please submit your expense reports by end of week.",
    "I appreciate your hard work on this project.",
    "Let's schedule a retrospective for the sprint that just ended.",
    "The new employee orientation is scheduled for next Monday.",
    "Can you share the access credentials for the staging environment?",
    "I've completed the code review, looks good with minor suggestions.",
    "The client requested a change in the delivery timeline.",
    "Please update the Jira tickets with your current progress.",
    "The team did an excellent job meeting the deadline.",
    "I'd like to nominate Alex for the quarterly recognition award.",
    "The infrastructure upgrade is planned for this weekend.",
    "Could you help onboard the new team member next week?",
    "The feedback from the user testing session was very positive.",
    "I'm working on the budget proposal and will share it by Friday.",
    "Let's align on the priorities for next sprint.",
    "Thank you for handling the client escalation professionally.",
    "The security audit results are ready for review.",
    "I've booked the conference room for our brainstorming session.",
    "Please make sure to update the shared document with your section.",
    "The HR department needs everyone to complete the annual survey.",
    "Great collaboration between the teams this quarter.",
    "I'll prepare the executive summary for tomorrow's board meeting.",
    "Could we get everyone's availability for the offsite next month?",
    "The performance metrics look strong this quarter.",
    "Thank you for the thorough analysis of the market trends.",
    "Let's discuss the resource allocation for the upcoming project.",
    "I've shared the updated org chart with the team.",
    "The training session on the new tools is scheduled for Wednesday.",
    "Please review the contract terms before we proceed.",
    "I'd be happy to mentor you on the new framework.",
    "The prototype demo went well, stakeholders approved the direction.",
    "Let's set up regular check-ins to track progress.",
    "Thank you for your patience while we resolved the system issue.",
    "I recommend we schedule a cross-team sync to avoid duplication.",
    "The project kickoff meeting is confirmed for next Tuesday.",
    "Please let me know if you need any resources or support.",
    "I've updated the risk register with the identified issues.",
    "The customer satisfaction scores improved this quarter.",
    "Let's finalize the roadmap before the end of the month.",
    "Thank you for the detailed documentation, it will help the team greatly.",
    "The approval from the stakeholders came through this morning.",
    "Could you prepare a brief summary for the leadership update?",
    "I've set up the testing environment for the new feature.",
    "Please feel free to reach out if you have any questions.",
    "The team retrospective highlighted several improvement areas we should address.",
]


def generate_synthetic_data(save_path: str = None) -> pd.DataFrame:
    """
    Generate synthetic workplace harassment dataset.
    
    Creates examples across five categories with proper labels
    for both toxicity and intent classification tasks.
    
    Args:
        save_path: Path to save the CSV. Defaults to SYNTHETIC_DATA_PATH.
        
    Returns:
        DataFrame with columns: text, toxicity_label, intent_label, source
    """
    if save_path is None:
        save_path = SYNTHETIC_DATA_PATH
    
    records = []
    
    # Passive-aggressive messages
    for msg in PASSIVE_AGGRESSIVE_MESSAGES:
        records.append({
            "text": msg,
            "toxicity_label": "toxic",
            "intent_label": "passive_aggressive",
            "source": "synthetic_passive_aggressive",
        })
    
    # Sarcasm messages
    for msg in SARCASM_MESSAGES:
        records.append({
            "text": msg,
            "toxicity_label": "toxic",
            "intent_label": "sarcasm",
            "source": "synthetic_sarcasm",
        })
    
    # Emoji harassment messages
    for msg in EMOJI_HARASSMENT_MESSAGES:
        records.append({
            "text": msg,
            "toxicity_label": "toxic",
            "intent_label": "harassment",
            "source": "synthetic_emoji_harassment",
        })
    
    # Subtle harassment messages
    for msg in SUBTLE_HARASSMENT_MESSAGES:
        records.append({
            "text": msg,
            "toxicity_label": "toxic",
            "intent_label": "harassment",
            "source": "synthetic_subtle_harassment",
        })
    
    # Neutral professional messages
    for msg in NEUTRAL_MESSAGES:
        records.append({
            "text": msg,
            "toxicity_label": "non-toxic",
            "intent_label": "neutral",
            "source": "synthetic_neutral",
        })
    
    df = pd.DataFrame(records)
    
    # Save to CSV
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    
    print(f"[Synthetic Generator] Generated {len(df)} synthetic examples:")
    print(f"  - Passive-aggressive: {len(PASSIVE_AGGRESSIVE_MESSAGES)}")
    print(f"  - Sarcasm: {len(SARCASM_MESSAGES)}")
    print(f"  - Emoji harassment: {len(EMOJI_HARASSMENT_MESSAGES)}")
    print(f"  - Subtle harassment: {len(SUBTLE_HARASSMENT_MESSAGES)}")
    print(f"  - Neutral professional: {len(NEUTRAL_MESSAGES)}")
    print(f"  Saved to: {save_path}")
    
    return df


if __name__ == "__main__":
    df = generate_synthetic_data()
    print(f"\nLabel distribution:")
    print(df.groupby(["toxicity_label", "intent_label"]).size())
