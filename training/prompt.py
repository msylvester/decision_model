def prompt(r):
    labels='ABCDEFGHIJKLMNOPQRSTUVWXYZ@'[:len(r['options'])]
    choices='\n'.join(f'{letter}) {option}' for letter,option in zip(labels,r['options']))
    return f"Choose one answer. Reply only with its single symbol.\n{r['question']}\n{choices}\nCustomer message: {r['observation']}\nAnswer symbol:"
