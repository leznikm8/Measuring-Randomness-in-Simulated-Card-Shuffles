import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import random

# Define the color notation from your Excel file
COLOR_NOTATION = {
    # Spades (Hue=160, Sat=0, varying Lum)
    '2♠': (160, 0, 0), '3♠': (160, 0, 13), '4♠': (160, 0, 26), '5♠': (160, 0, 39),
    '6♠': (160, 0, 52), '7♠': (160, 0, 65), '8♠': (160, 0, 78), '9♠': (160, 0, 91),
    '10♠': (160, 0, 104), 'J♠': (160, 0, 117), 'Q♠': (160, 0, 130), 'K♠': (160, 0, 143), 'A♠': (160, 0, 156),
    
    # Clubs (Hue=160, Sat=240, varying Lum)
    '2♣': (160, 240, 70), '3♣': (160, 240, 83), '4♣': (160, 240, 96), '5♣': (160, 240, 109),
    '6♣': (160, 240, 122), '7♣': (160, 240, 135), '8♣': (160, 240, 148), '9♣': (160, 240, 161),
    '10♣': (160, 240, 174), 'J♣': (160, 240, 187), 'Q♣': (160, 240, 200), 'K♣': (160, 240, 213), 'A♣': (160, 240, 226),
    
    # Diamonds (Hue=78, Sat=240, varying Lum)
    '2♦': (78, 240, 70), '3♦': (78, 240, 83), '4♦': (78, 240, 96), '5♦': (78, 240, 109),
    '6♦': (78, 240, 122), '7♦': (78, 240, 135), '8♦': (78, 240, 148), '9♦': (78, 240, 161),
    '10♦': (78, 240, 174), 'J♦': (78, 240, 187), 'Q♦': (78, 240, 200), 'K♦': (78, 240, 213), 'A♦': (78, 240, 226),
    
    # Hearts (Hue=0, Sat=240, varying Lum)
    '2♥': (0, 240, 70), '3♥': (0, 240, 83), '4♥': (0, 240, 96), '5♥': (0, 240, 109),
    '6♥': (0, 240, 122), '7♥': (0, 240, 135), '8♥': (0, 240, 148), '9♥': (0, 240, 161),
    '10♥': (0, 240, 174), 'J♥': (0, 240, 187), 'Q♥': (0, 240, 200), 'K♥': (0, 240, 213), 'A♥': (0, 240, 226),
}

def riffle_shuffle(deck):
    """
    Perform a single riffle shuffle using the Gilbert-Shannon-Reeds (GSR) model.
    
    The GSR model:
    1. Cut the deck into two halves (using binomial distribution)
    2. Drop cards from each half with probability proportional to remaining cards
    
    Parameters:
    -----------
    deck : list
        List of cards to shuffle
    
    Returns:
    --------
    list : The shuffled deck
    """
    n = len(deck)
    
    # Step 1: Cut the deck
    # In GSR model, cut position follows binomial distribution
    # This simulates the natural variation in where humans cut
    cut_position = np.random.binomial(n, 0.5)
    
    # Split into two halves
    left_half = deck[:cut_position]
    right_half = deck[cut_position:]
    
    # Step 2: Riffle (interleave) the two halves
    result = []
    left_idx = 0
    right_idx = 0
    
    while left_idx < len(left_half) or right_idx < len(right_half):
        # Calculate remaining cards in each half
        left_remaining = len(left_half) - left_idx
        right_remaining = len(right_half) - right_idx
        
        if left_remaining == 0:
            # Only right half has cards left
            result.append(right_half[right_idx])
            right_idx += 1
        elif right_remaining == 0:
            # Only left half has cards left
            result.append(left_half[left_idx])
            left_idx += 1
        else:
            # Both halves have cards - choose based on probability
            # Probability of dropping from left = left_remaining / (left_remaining + right_remaining)
            prob_left = left_remaining / (left_remaining + right_remaining)
            
            if random.random() < prob_left:
                result.append(left_half[left_idx])
                left_idx += 1
            else:
                result.append(right_half[right_idx])
                right_idx += 1
    
    return result


def multiple_riffle_shuffles(deck, num_shuffles):
    """
    Perform multiple riffle shuffles on a deck.
    
    Parameters:
    -----------
    deck : list
        Initial deck configuration
    num_shuffles : int
        Number of riffle shuffles to perform
    
    Returns:
    --------
    list : The deck after all shuffles
    """
    current_deck = deck.copy()
    for i in range(num_shuffles):
        current_deck = riffle_shuffle(current_deck)
    return current_deck


def hsl_to_rgb(h, s, l):
    """
    Convert HSL to RGB values.
    H: 0-360, S: 0-255, L: 0-255
    Returns RGB values in 0-1 range for matplotlib
    """
    # Normalize to 0-1 range
    h = h / 360.0
    s = s / 255.0
    l = l / 255.0
    
    if s == 0:
        # Grayscale
        return (l, l, l)
    
    def hue_to_rgb(p, q, t):
        if t < 0:
            t += 1
        if t > 1:
            t -= 1
        if t < 1/6:
            return p + (q - p) * 6 * t
        if t < 1/2:
            return q
        if t < 2/3:
            return p + (q - p) * (2/3 - t) * 6
        return p
    
    q = l * (1 + s) if l < 0.5 else l + s - l * s
    p = 2 * l - q
    
    r = hue_to_rgb(p, q, h + 1/3)
    g = hue_to_rgb(p, q, h)
    b = hue_to_rgb(p, q, h - 1/3)
    
    return (r, g, b)

def calculate_morans_i(shuffled_deck, original_deck):
    """
    Calculate Moran's I statistic for spatial autocorrelation.
    
    Moran's I measures whether similar cards are clustered together in space.
    We test both suits AND ranks to get a comprehensive measure.
    
    Parameters:
    -----------
    shuffled_deck : list
        Deck after shuffling
    original_deck : list
        Original ordered deck
    
    Returns:
    --------
    dict : Results for both suit-based and rank-based Moran's I
    """
    
    def compute_morans_i_for_attribute(attribute_grid):
        """Helper function to compute Moran's I for a given attribute grid"""
        n = 52
        mean_value = np.mean(attribute_grid)
        deviations = attribute_grid - mean_value
        
        # Define spatial weights (adjacency matrix) - edge neighbors only
        numerator = 0
        denominator = np.sum(deviations ** 2)
        W = 0  # Total number of neighbor connections
        
        # For each cell, check its neighbors (up, down, left, right)
        for i in range(13):
            for j in range(4):
                neighbors = []
                # Up, Down, Left, Right
                if i > 0:
                    neighbors.append((i-1, j))
                if i < 12:
                    neighbors.append((i+1, j))
                if j > 0:
                    neighbors.append((i, j-1))
                if j < 3:
                    neighbors.append((i, j+1))
                
                # For each neighbor, calculate the product of deviations
                for ni, nj in neighbors:
                    numerator += deviations[i, j] * deviations[ni, nj]
                    W += 1
        
        if denominator == 0:
            return 0, 0, 0
        
        # Calculate Moran's I
        morans_i = (n / W) * (numerator / denominator)
        
        # Expected value under null hypothesis (random distribution)
        expected_i = -1 / (n - 1)
        
        # Calculate variance for Moran's I
        # Using simplified approximation: Var(I) ≈ 1/(n-1) for regular lattice
        # This is reasonable for our 13x4 grid with edge adjacency
        variance_i = 1.0 / (n - 1)
        
        # Z-score: measures how many standard deviations away from expected
        if variance_i > 0:
            z_score = (morans_i - expected_i) / np.sqrt(variance_i)
        else:
            z_score = 0
        
        return morans_i, expected_i, z_score
    
    # Test 1: Suit-based Moran's I
    # Assign numeric values matching Excel column order: Spade=0, Clubs=1, Diamond=2, Hearts=3
    suit_values = {'♠': 0, '♣': 1, '♦': 2, '♥': 3}
    suit_grid = np.zeros((13, 4))
    
    for original_pos, card in enumerate(original_deck):
        new_pos = shuffled_deck.index(card)
        row = new_pos // 4
        col = new_pos % 4
        suit = card[-1]
        suit_grid[row, col] = suit_values[suit]
    
    suit_i, suit_exp, suit_z = compute_morans_i_for_attribute(suit_grid)
    
    # Test 2: Rank-based Moran's I
    rank_values = {'2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8, 
                   '9': 9, '10': 10, 'J': 11, 'Q': 12, 'K': 13, 'A': 14}
    rank_grid = np.zeros((13, 4))
    
    for original_pos, card in enumerate(original_deck):
        new_pos = shuffled_deck.index(card)
        row = new_pos // 4
        col = new_pos % 4
        rank = card[:-1]
        rank_grid[row, col] = rank_values[rank]
    
    rank_i, rank_exp, rank_z = compute_morans_i_for_attribute(rank_grid)
    
    # Interpretation based on Moran's I VALUE directly
    # I close to 1 = strong clustering
    # I close to -1/(n-1) ≈ -0.02 = random
    # I << -0.02 = dispersion
    
    def interpret_morans(I, z):
        # Use both the I value and z-score for interpretation
        if I > 0.5:
            strength = "Very strong clustering"
        elif I > 0.3:
            strength = "Strong clustering"
        elif I > 0.1:
            strength = "Moderate clustering"
        elif I > 0:
            strength = "Weak clustering"
        elif I > -0.1:
            strength = "Random (no pattern)"
        else:
            strength = "Dispersed"
        
        # Add significance from z-score
        if abs(z) > 2.58:
            significance = "highly significant"
        elif abs(z) > 1.96:
            significance = "significant"
        elif abs(z) > 1.65:
            significance = "moderately significant"
        else:
            significance = "not significant"
        
        return f"{strength} ({significance})"
    
    # Combined interpretation - stricter criteria
    if suit_i > 0.1 or rank_i > 0.1:
        overall = "NOT RANDOM - Spatial clustering detected"
    elif abs(suit_z) > 1.96 or abs(rank_z) > 1.96:
        overall = "NOT RANDOM - Statistically significant patterns"
    else:
        overall = "RANDOM - No significant spatial patterns"
    
    return {
        'suit': {
            'morans_i': suit_i,
            'expected': suit_exp,
            'z_score': suit_z,
            'interpretation': interpret_morans(suit_i, suit_z)
        },
        'rank': {
            'morans_i': rank_i,
            'expected': rank_exp,
            'z_score': rank_z,
            'interpretation': interpret_morans(rank_i, rank_z)
        },
        'overall': overall
    }


def calculate_entropy(shuffled_deck, original_deck):
    """
    Calculate Shannon entropy to measure randomness.
    
    We calculate entropy in multiple ways:
    1. Position entropy for each suit - how spread out are cards of each suit?
    2. Neighbor entropy - how predictable are adjacent cards?
    3. Overall permutation entropy
    
    Parameters:
    -----------
    shuffled_deck : list
        Deck after shuffling
    original_deck : list
        Original ordered deck
    
    Returns:
    --------
    dict : Various entropy measures
    """
    
    # 1. SUIT POSITION ENTROPY
    suit_positions = {'♠': [], '♣': [], '♦': [], '♥': []}
    
    for original_pos, card in enumerate(original_deck):
        new_pos = shuffled_deck.index(card)
        suit = card[-1]
        suit_positions[suit].append(new_pos)
    
    # Divide positions into bins
    num_bins = 13
    bin_size = 52 // num_bins
    
    suit_entropies = {}
    for suit, positions in suit_positions.items():
        # Count how many cards of this suit fall into each bin
        bin_counts = np.zeros(num_bins)
        for pos in positions:
            bin_idx = min(pos // bin_size, num_bins - 1)
            bin_counts[bin_idx] += 1
        
        # Calculate entropy: H = -Σ p(i) * log2(p(i))
        total = len(positions)
        if total == 0:
            # No cards of this suit (shouldn't happen, but be safe)
            normalized_entropy = 0
        else:
            probabilities = bin_counts / total
            entropy = 0
            for p in probabilities:
                if p > 0:  # Only calculate for non-zero probabilities
                    entropy -= p * np.log2(p)
            
            # Maximum entropy for uniform distribution
            max_entropy = np.log2(num_bins)
            normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0
        
        suit_entropies[suit] = {
            'entropy': entropy if total > 0 else 0,
            'max_entropy': np.log2(num_bins),
            'normalized': normalized_entropy
        }
    
    # Average normalized entropy across suits
    avg_suit_entropy = np.mean([s['normalized'] for s in suit_entropies.values()])
    
    # 2. NEIGHBOR ENTROPY
    neighbor_pairs = {'♠': {'♠': 0, '♣': 0, '♦': 0, '♥': 0},
                      '♣': {'♠': 0, '♣': 0, '♦': 0, '♥': 0},
                      '♦': {'♠': 0, '♣': 0, '♦': 0, '♥': 0},
                      '♥': {'♠': 0, '♣': 0, '♦': 0, '♥': 0}}
    
    for i in range(len(shuffled_deck) - 1):
        suit1 = shuffled_deck[i][-1]
        suit2 = shuffled_deck[i+1][-1]
        neighbor_pairs[suit1][suit2] += 1
    
    # Calculate conditional entropy H(Suit_i+1 | Suit_i)
    total_entropy = 0
    total_counts = 0
    
    for suit1, followers in neighbor_pairs.items():
        total_for_suit = sum(followers.values())
        if total_for_suit > 0:
            entropy_for_suit = 0
            for count in followers.values():
                if count > 0:  # Only calculate for non-zero counts
                    p = count / total_for_suit
                    entropy_for_suit -= p * np.log2(p)
            total_entropy += entropy_for_suit * total_for_suit
            total_counts += total_for_suit
    
    neighbor_entropy = total_entropy / total_counts if total_counts > 0 else 0
    max_neighbor_entropy = np.log2(4)  # Maximum when all 4 suits equally likely
    normalized_neighbor_entropy = neighbor_entropy / max_neighbor_entropy if max_neighbor_entropy > 0 else 0
    
    # 3. RANK POSITION ENTROPY
    rank_positions = {str(i): [] for i in range(2, 11)}
    rank_positions.update({'J': [], 'Q': [], 'K': [], 'A': []})
    
    for original_pos, card in enumerate(original_deck):
        new_pos = shuffled_deck.index(card)
        rank = card[:-1]
        rank_positions[rank].append(new_pos)
    
    rank_entropies = []
    for rank, positions in rank_positions.items():
        if len(positions) == 0:
            # No cards of this rank (shouldn't happen)
            rank_entropies.append(0)
            continue
            
        bin_counts = np.zeros(num_bins)
        for pos in positions:
            bin_idx = min(pos // bin_size, num_bins - 1)
            bin_counts[bin_idx] += 1
        
        total = len(positions)
        probabilities = bin_counts / total
        entropy = 0
        for p in probabilities:
            if p > 0:  # Only calculate for non-zero probabilities
                entropy -= p * np.log2(p)
        
        max_entropy = np.log2(num_bins)
        normalized = entropy / max_entropy if max_entropy > 0 else 0
        rank_entropies.append(normalized)
    
    avg_rank_entropy = np.mean(rank_entropies) if len(rank_entropies) > 0 else 0
    
    # OVERALL ASSESSMENT
    overall_entropy = (avg_suit_entropy + normalized_neighbor_entropy + avg_rank_entropy) / 3
    
    # Interpretation
    if overall_entropy > 0.9:
        interpretation = "RANDOM - Very high entropy"
    elif overall_entropy > 0.8:
        interpretation = "MOSTLY RANDOM - High entropy"
    elif overall_entropy > 0.6:
        interpretation = "PARTIALLY RANDOM - Moderate entropy"
    elif overall_entropy > 0.4:
        interpretation = "NOT RANDOM - Low entropy"
    else:
        interpretation = "NOT RANDOM - Very low entropy"
    
    return {
        'suit_entropy': avg_suit_entropy,
        'neighbor_entropy': normalized_neighbor_entropy,
        'rank_entropy': avg_rank_entropy,
        'overall_entropy': overall_entropy,
        'interpretation': interpretation,
        'details': {
            'suit_entropies': suit_entropies,
            'max_entropy': np.log2(num_bins)
        }
    }


def analyze_entropy_distribution(original_deck, num_shuffles=7, num_trials=1000):
    """
    Run multiple shuffle trials and analyze the distribution of entropy scores.
    
    Parameters:
    -----------
    original_deck : list
        The ordered deck to start with
    num_shuffles : int
        Number of shuffles per trial
    num_trials : int
        Number of trials to run
    
    Returns:
    --------
    dict : Statistics about entropy distribution
    """
    print(f"\nRunning {num_trials} trials of {num_shuffles} shuffles each...")
    print("This may take a moment...\n")
    
    overall_entropies = []
    suit_entropies = []
    neighbor_entropies = []
    rank_entropies = []
    morans_suit = []
    morans_rank = []
    
    for trial in range(num_trials):
        if (trial + 1) % 100 == 0:
            print(f"Completed {trial + 1}/{num_trials} trials...")
        
        # Shuffle the deck
        shuffled = multiple_riffle_shuffles(original_deck, num_shuffles)
        
        # Calculate metrics
        entropy = calculate_entropy(shuffled, original_deck)
        morans = calculate_morans_i(shuffled, original_deck)
        
        overall_entropies.append(entropy['overall_entropy'])
        suit_entropies.append(entropy['suit_entropy'])
        neighbor_entropies.append(entropy['neighbor_entropy'])
        rank_entropies.append(entropy['rank_entropy'])
        morans_suit.append(morans['suit']['morans_i'])
        morans_rank.append(morans['rank']['morans_i'])
    
    # Calculate statistics
    stats_dict = {
        'overall_entropy': {
            'mean': np.mean(overall_entropies),
            'std': np.std(overall_entropies),
            'min': np.min(overall_entropies),
            'max': np.max(overall_entropies),
            'median': np.median(overall_entropies),
            'q25': np.percentile(overall_entropies, 25),
            'q75': np.percentile(overall_entropies, 75)
        },
        'suit_entropy': {
            'mean': np.mean(suit_entropies),
            'std': np.std(suit_entropies)
        },
        'neighbor_entropy': {
            'mean': np.mean(neighbor_entropies),
            'std': np.std(neighbor_entropies)
        },
        'rank_entropy': {
            'mean': np.mean(rank_entropies),
            'std': np.std(rank_entropies)
        },
        'morans_suit': {
            'mean': np.mean(morans_suit),
            'std': np.std(morans_suit)
        },
        'morans_rank': {
            'mean': np.mean(morans_rank),
            'std': np.std(morans_rank)
        },
        'raw_data': {
            'overall_entropies': overall_entropies,
            'suit_entropies': suit_entropies,
            'neighbor_entropies': neighbor_entropies,
            'rank_entropies': rank_entropies,
            'morans_suit': morans_suit,
            'morans_rank': morans_rank
        }
    }
    
    # Print summary
    print("\n" + "=" * 60)
    print(f"ENTROPY DISTRIBUTION ANALYSIS ({num_trials} trials, {num_shuffles} shuffles)")
    print("=" * 60)
    print("\nOVERALL ENTROPY:")
    print(f"  Mean:   {stats_dict['overall_entropy']['mean']:.4f}")
    print(f"  Std:    {stats_dict['overall_entropy']['std']:.4f}")
    print(f"  Median: {stats_dict['overall_entropy']['median']:.4f}")
    print(f"  Range:  [{stats_dict['overall_entropy']['min']:.4f}, {stats_dict['overall_entropy']['max']:.4f}]")
    print(f"  Q25-Q75: [{stats_dict['overall_entropy']['q25']:.4f}, {stats_dict['overall_entropy']['q75']:.4f}]")
    
    print("\nCOMPONENT ENTROPIES (mean ± std):")
    print(f"  Suit entropy:     {stats_dict['suit_entropy']['mean']:.4f} ± {stats_dict['suit_entropy']['std']:.4f}")
    print(f"  Neighbor entropy: {stats_dict['neighbor_entropy']['mean']:.4f} ± {stats_dict['neighbor_entropy']['std']:.4f}")
    print(f"  Rank entropy:     {stats_dict['rank_entropy']['mean']:.4f} ± {stats_dict['rank_entropy']['std']:.4f}")
    
    print("\nMORAN'S I (mean ± std):")
    print(f"  Suits: {stats_dict['morans_suit']['mean']:.4f} ± {stats_dict['morans_suit']['std']:.4f}")
    print(f"  Ranks: {stats_dict['morans_rank']['mean']:.4f} ± {stats_dict['morans_rank']['std']:.4f}")
    print("=" * 60)
    
    # Create visualizations
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Overall entropy histogram
    axes[0, 0].hist(overall_entropies, bins=30, edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(np.mean(overall_entropies), color='red', linestyle='--', 
                       label=f'Mean: {np.mean(overall_entropies):.3f}')
    axes[0, 0].set_xlabel('Overall Entropy')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Distribution of Overall Entropy')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)
    
    # Suit entropy histogram
    axes[0, 1].hist(suit_entropies, bins=30, edgecolor='black', alpha=0.7, color='cyan')
    axes[0, 1].axvline(np.mean(suit_entropies), color='red', linestyle='--',
                       label=f'Mean: {np.mean(suit_entropies):.3f}')
    axes[0, 1].set_xlabel('Suit Entropy')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Distribution of Suit Entropy')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)
    
    # Neighbor entropy histogram
    axes[0, 2].hist(neighbor_entropies, bins=30, edgecolor='black', alpha=0.7, color='orange')
    axes[0, 2].axvline(np.mean(neighbor_entropies), color='red', linestyle='--',
                       label=f'Mean: {np.mean(neighbor_entropies):.3f}')
    axes[0, 2].set_xlabel('Neighbor Entropy')
    axes[0, 2].set_ylabel('Frequency')
    axes[0, 2].set_title('Distribution of Neighbor Entropy')
    axes[0, 2].legend()
    axes[0, 2].grid(alpha=0.3)
    
    # Rank entropy histogram
    axes[1, 0].hist(rank_entropies, bins=30, edgecolor='black', alpha=0.7, color='green')
    axes[1, 0].axvline(np.mean(rank_entropies), color='red', linestyle='--',
                       label=f'Mean: {np.mean(rank_entropies):.3f}')
    axes[1, 0].set_xlabel('Rank Entropy')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].set_title('Distribution of Rank Entropy')
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)
    
    # Moran's I (suits) histogram
    axes[1, 1].hist(morans_suit, bins=30, edgecolor='black', alpha=0.7, color='purple')
    axes[1, 1].axvline(np.mean(morans_suit), color='red', linestyle='--',
                       label=f'Mean: {np.mean(morans_suit):.3f}')
    axes[1, 1].axvline(0, color='black', linestyle='-', alpha=0.3)
    axes[1, 1].set_xlabel("Moran's I (Suits)")
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title("Distribution of Moran's I (Suits)")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)
    
    # Moran's I (ranks) histogram
    axes[1, 2].hist(morans_rank, bins=30, edgecolor='black', alpha=0.7, color='brown')
    axes[1, 2].axvline(np.mean(morans_rank), color='red', linestyle='--',
                       label=f'Mean: {np.mean(morans_rank):.3f}')
    axes[1, 2].axvline(0, color='black', linestyle='-', alpha=0.3)
    axes[1, 2].set_xlabel("Moran's I (Ranks)")
    axes[1, 2].set_ylabel('Frequency')
    axes[1, 2].set_title("Distribution of Moran's I (Ranks)")
    axes[1, 2].legend()
    axes[1, 2].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('entropy_distribution.png', dpi=150, bbox_inches='tight')
    print("\nHistograms saved as 'entropy_distribution.png'")
    plt.show()
    
    return stats_dict


def analyze_shuffle_randomness(shuffled_deck, original_deck):
    """
    Comprehensive analysis of shuffle randomness.
    
    Parameters:
    -----------
    shuffled_deck : list
        Deck after shuffling
    original_deck : list
        Original ordered deck
    
    Returns:
    --------
    dict : Dictionary with all test results
    """
    morans = calculate_morans_i(shuffled_deck, original_deck)
    entropy = calculate_entropy(shuffled_deck, original_deck)
    
    print("=" * 60)
    print("SHUFFLE RANDOMNESS ANALYSIS")
    print("=" * 60)
    print("\n1. MORAN'S I (Spatial Autocorrelation)")
    print("   Testing for clustering of similar cards...")
    print(f"\n   SUITS:")
    print(f"     Moran's I: {morans['suit']['morans_i']:7.4f}")
    print(f"     Expected:  {morans['suit']['expected']:7.4f}")
    print(f"     Z-score:   {morans['suit']['z_score']:7.4f}")
    print(f"     Result:    {morans['suit']['interpretation']}")
    print(f"\n   RANKS:")
    print(f"     Moran's I: {morans['rank']['morans_i']:7.4f}")
    print(f"     Expected:  {morans['rank']['expected']:7.4f}")
    print(f"     Z-score:   {morans['rank']['z_score']:7.4f}")
    print(f"     Result:    {morans['rank']['interpretation']}")
    print(f"\n   OVERALL: {morans['overall']}")
    print(f"   (I > 0.1 indicates clustering)")
    
    print("\n2. SHANNON ENTROPY (Information Content)")
    print(f"   Measuring randomness via entropy...")
    print(f"   Suit entropy:     {entropy['suit_entropy']:.4f} (normalized)")
    print(f"   Neighbor entropy: {entropy['neighbor_entropy']:.4f} (normalized)")
    print(f"   Rank entropy:     {entropy['rank_entropy']:.4f} (normalized)")
    print(f"   Overall entropy:  {entropy['overall_entropy']:.4f}")
    print(f"   Result:           {entropy['interpretation']}")
    print(f"   (1.0 = maximum randomness, 0.0 = completely ordered)")
    print("=" * 60)
    
    return {
        'morans_i': morans,
        'entropy': entropy
    }


def create_deck_matrix(shuffled_deck, original_deck, title="Card Deck Matrix", figsize=(10, 14)):
    """
    Create a 13x4 matrix visualization tracking where cards from the ORIGINAL deck ended up.
    
    The grid represents 52 fixed positions (seats):
    - Seat 0 = (row 0, col 0), Seat 1 = (row 0, col 1), ..., Seat 51 = (row 12, col 3)
    
    We track where each card from its ORIGINAL position moved to:
    - Original: 2♠ at seat 0 → After shuffle: 2♠ at seat X → Display 2♠ at seat X
    
    Parameters:
    -----------
    shuffled_deck : list
        List of 52 card strings after shuffling
    original_deck : list
        List of 52 card strings in original order (before shuffling)
    title : str
        Title for the plot
    figsize : tuple
        Figure size (width, height)
    
    Returns:
    --------
    fig, ax : matplotlib figure and axis objects
    """
    if len(shuffled_deck) != 52 or len(original_deck) != 52:
        raise ValueError(f"Both decks must have 52 cards")
    
    # Create a 13x4 grid with RGB colors
    grid = np.ones((13, 4, 3))  # Default white
    grid_cards = [[None for _ in range(4)] for _ in range(13)]  # Track which card is where
    
    # For each card in the ORIGINAL deck, find where it ended up in the SHUFFLED deck
    for original_position, card in enumerate(original_deck):
        # Find where this card is in the shuffled deck
        try:
            new_position = shuffled_deck.index(card)
        except ValueError:
            print(f"Warning: Card '{card}' not found in shuffled deck")
            continue
        
        if card not in COLOR_NOTATION:
            print(f"Warning: Card '{card}' not found in color notation")
            continue
            
        # Get the card's color (based on its identity)
        h, s, l = COLOR_NOTATION[card]
        rgb = hsl_to_rgb(h, s, l)
        
        # Convert new position to grid coordinates
        row = new_position // 4
        col = new_position % 4
        
        # Place the card at its NEW position with its color
        grid[row, col] = rgb
        grid_cards[row][col] = card
    
    # Create the plot
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(grid, aspect='auto', interpolation='nearest')
    
    # Add text labels showing which card is at each position
    for row in range(13):
        for col in range(4):
            card = grid_cards[row][col]
            if card is None:
                continue
                
            # Determine text color for visibility
            bg_color = grid[row, col]
            luminance = 0.299 * bg_color[0] + 0.587 * bg_color[1] + 0.114 * bg_color[2]
            text_color = 'white' if luminance < 0.5 else 'black'
            
            # Display the card name
            ax.text(col, row, card,
                   ha='center', va='center', fontsize=11, fontweight='bold',
                   color=text_color)
    
    # Set ticks and labels
    ax.set_xticks(range(4))
    ax.set_yticks(range(13))
    ax.set_xticklabels(['Col 0', 'Col 1', 'Col 2', 'Col 3'], fontsize=12)
    ax.set_yticklabels([f'Row {i}' for i in range(13)], fontsize=10)
    
    # Labels
    ax.set_xlabel('Column', fontsize=14, fontweight='bold')
    ax.set_ylabel('Row', fontsize=14, fontweight='bold')
    ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
    
    # Add grid
    ax.set_xticks(np.arange(4) - 0.5, minor=True)
    ax.set_yticks(np.arange(13) - 0.5, minor=True)
    ax.grid(which='minor', color='gray', linestyle='-', linewidth=2)
    
    plt.tight_layout()
    return fig, ax




# Example usage:
if __name__ == "__main__":
    # Create an ordered deck arranged by suits in columns
    # Column 0: Spades, Column 1: Clubs, Column 2: Diamonds, Column 3: Hearts
    # Rows go from 2 (top) to Ace (bottom)
    ordered_deck = [
        '2♠', '2♣', '2♦', '2♥',
        '3♠', '3♣', '3♦', '3♥',
        '4♠', '4♣', '4♦', '4♥',
        '5♠', '5♣', '5♦', '5♥',
        '6♠', '6♣', '6♦', '6♥',
        '7♠', '7♣', '7♦', '7♥',
        '8♠', '8♣', '8♦', '8♥',
        '9♠', '9♣', '9♦', '9♥',
        '10♠', '10♣', '10♦', '10♥',
        'J♠', 'J♣', 'J♦', 'J♥',
        'Q♠', 'Q♣', 'Q♦', 'Q♥',
        'K♠', 'K♣', 'K♦', 'K♥',
        'A♠', 'A♣', 'A♦', 'A♥'
    ]
    # Visualize progression of shuffles using card matrix
    shuffle_counts = [0, 1, 3, 5, 7]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 20))
    axes = axes.flatten()
    
    for idx, num_shuffles in enumerate(shuffle_counts):
        if num_shuffles == 0:
            current_deck = ordered_deck.copy()
        else:
            current_deck = multiple_riffle_shuffles(ordered_deck, num_shuffles)
        
        # Create card matrix on subplot - tracking where original cards moved
        ranks = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A']
        suits = ['♠', '♣', '♦', '♥']
        grid = np.ones((13, 4, 3))
        grid_cards = [[None for _ in range(4)] for _ in range(13)]
        
        # Track where each card from ORIGINAL deck ended up
        for original_position, card in enumerate(ordered_deck):
            try:
                new_position = current_deck.index(card)
            except ValueError:
                continue
            
            if card not in COLOR_NOTATION:
                continue
                
            h, s, l = COLOR_NOTATION[card]
            rgb = hsl_to_rgb(h, s, l)
            
            row = new_position // 4
            col = new_position % 4
            
            grid[row, col] = rgb
            grid_cards[row][col] = card
        
        axes[idx].imshow(grid, aspect='auto', interpolation='nearest')
        
        # Add text labels
        for row in range(13):
            for col in range(4):
                card = grid_cards[row][col]
                if card is None:
                    continue
                    
                bg_color = grid[row, col]
                luminance = 0.299 * bg_color[0] + 0.587 * bg_color[1] + 0.114 * bg_color[2]
                text_color = 'white' if luminance < 0.5 else 'black'
                
                axes[idx].text(col, row, card,
                             ha='center', va='center', fontsize=8, fontweight='bold',
                             color=text_color)
        
        axes[idx].set_xticks(range(4))
        axes[idx].set_yticks(range(13))
        axes[idx].set_title(f'After {num_shuffles} Shuffle{"s" if num_shuffles != 1 else ""}', 
                           fontsize=13, fontweight='bold')
        axes[idx].set_xticks(np.arange(4) - 0.5, minor=True)
        axes[idx].set_yticks(np.arange(13) - 0.5, minor=True)
        axes[idx].grid(which='minor', color='gray', linestyle='-', linewidth=2)
    
    # Hide the last subplot
    axes[-1].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    # Example: Analyze randomness for different shuffle counts
    print("\n=== RANDOMNESS ANALYSIS ===\n")
    
    
    # Example: Analyze randomness for different shuffle counts
    print("\n=== SINGLE SHUFFLE ANALYSIS ===\n")
    
    test_shuffles = [0, 1, 3, 7]
    for num in test_shuffles:
        if num == 0:
            deck = ordered_deck.copy()
        else:
            deck = multiple_riffle_shuffles(ordered_deck, num)
        
        print(f"\nAfter {num} shuffle(s):")
        analyze_shuffle_randomness(deck, ordered_deck)
    
    # Run distribution analysis for 7 shuffles
    print("\n" + "=" * 60)
    print("DISTRIBUTION ANALYSIS")
    print("=" * 60)
    entropy_stats = analyze_entropy_distribution(ordered_deck, num_shuffles=7, num_trials=10000)
    
    
    
    