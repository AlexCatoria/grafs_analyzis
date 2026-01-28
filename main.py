import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from collections import defaultdict, deque

class DigraphAnalyzer:
    def __init__(self, filename):
        self.filename = filename
        self.n = 0
        self.edges = []
        self.adjacency_list = defaultdict(list)
        self.reversed_adjacency_list = defaultdict(list)
        self.in_degree = defaultdict(int)
        self.out_degree = defaultdict(int)
        self.read_graph()
        self.build_adjacency_lists()

    def read_graph(self):
        with open(self.filename, 'r') as f:
            lines = f.readlines()
            self.n = int(lines[0].strip())
            for line in lines[1:]:
                if line.strip():
                    u, v = map(int, line.strip().split())
                    self.edges.append((u, v))

    def build_adjacency_lists(self):
        for u, v in self.edges:
            self.adjacency_list[u].append(v)
            self.reversed_adjacency_list[v].append(u)
            self.out_degree[u] += 1
            self.in_degree[v] += 1

    def print_degrees(self):
        print("Полустепени исхода вершин:")
        print(", ".join(str(self.out_degree.get(i, 0)) for i in range(1, self.n+1)))
        print("Полустепени захода вершин:")
        print(", ".join(str(self.in_degree.get(i, 0)) for i in range(1, self.n+1)))

    def floyd_warshall(self):
        reachability = np.zeros((self.n+1, self.n+1), dtype=int)

        for u, v in self.edges:
            reachability[u][v] = 1

        for i in range(1, self.n+1):
            reachability[i][i] = 1

        for k in range(1, self.n+1):
            for i in range(1, self.n+1):
                for j in range(1, self.n+1):
                    reachability[i][j] = reachability[i][j] or (reachability[i][k] and reachability[k][j])

        return reachability

    def strong_connectivity_matrix(self, reachability):
        strong = np.zeros((self.n+1, self.n+1), dtype=int)
        for i in range(1, self.n+1):
            for j in range(1, self.n+1):
                strong[i][j] = reachability[i][j] and reachability[j][i]
        return strong

    def kosaraju(self):
        visited = [False] * (self.n + 1)
        order = []

        def dfs(u):
            stack = [(u, False)]
            while stack:
                node, processed = stack.pop()
                if processed:
                    order.append(node)
                    continue
                if visited[node]:
                    continue
                visited[node] = True
                stack.append((node, True))
                for v in self.adjacency_list.get(node, []):
                    if not visited[v]:
                        stack.append((v, False))

        for i in range(1, self.n + 1):
            if not visited[i]:
                dfs(i)

        visited = [False] * (self.n + 1)
        components = [0] * (self.n + 1)
        current_component = 0

        def reverse_dfs(u):
            stack = [u]
            visited[u] = True
            component_nodes = []
            while stack:
                node = stack.pop()
                component_nodes.append(node)
                for v in self.reversed_adjacency_list.get(node, []):
                    if not visited[v]:
                        visited[v] = True
                        stack.append(v)
            return component_nodes

        for i in reversed(order):
            if not visited[i]:
                current_component += 1
                component_nodes = reverse_dfs(i)
                for node in component_nodes:
                    components[node] = current_component

        return components

    def spanning_tree(self):
        visited = [False] * (self.n + 1)
        tree_edges = []

        def dfs(u):
            stack = [u]
            visited[u] = True
            while stack:
                node = stack.pop()
                for v in self.adjacency_list.get(node, []):
                    if not visited[v]:
                        visited[v] = True
                        tree_edges.append((node, v))
                        stack.append(v)

        for i in range(1, self.n + 1):
            if not visited[i]:
                dfs(i)

        return tree_edges

    def visualize_original_graph(self):
        G = nx.DiGraph()
        G.add_nodes_from(range(1, self.n+1))
        G.add_edges_from(self.edges)

        fig, ax = plt.subplots(figsize=(12, 8))
        pos = nx.spring_layout(G)

        nx.draw(G, pos, ax=ax, with_labels=True, node_color='lightblue',
               node_size=800, arrows=True, arrowsize=20)
        ax.set_title("Рисунок 1: Исходный ориентированный граф", fontsize=14, pad=20)
        fig.text(0.5, 0.05, f"Всего вершин: {self.n}, ребер: {len(self.edges)}",
                ha='center', fontsize=12)

        plt.tight_layout(rect=[0, 0.1, 1, 0.95])
        plt.show()

    def visualize_components(self, components):
        G = nx.DiGraph()
        G.add_nodes_from(range(1, self.n+1))
        G.add_edges_from(self.edges)

        fig, ax = plt.subplots(figsize=(12, 8))
        pos = nx.spring_layout(G)

        color_map = [components[i] for i in range(1, self.n+1)]
        nx.draw(G, pos, ax=ax, with_labels=True, node_color=color_map,
               cmap=plt.cm.tab20, node_size=800, arrows=True, arrowsize=20)
        ax.set_title("Рисунок 2: Компоненты сильной связности", fontsize=14, pad=20)
        fig.text(0.5, 0.05, "Цвета вершин соответствуют различным компонентам сильной связности",
                ha='center', fontsize=12)

        plt.tight_layout(rect=[0, 0.1, 1, 0.95])
        plt.show()

    def visualize_condensation(self, components):
        component_nodes = defaultdict(list)
        for node in range(1, self.n+1):
            component_nodes[components[node]].append(node)

        C = nx.DiGraph()
        edge_set = set()

        for u, v in self.edges:
            cu = components[u]
            cv = components[v]
            if cu != cv and (cu, cv) not in edge_set:
                C.add_edge(cu, cv)
                edge_set.add((cu, cv))

        fig, ax = plt.subplots(figsize=(10, 6))
        pos = nx.spring_layout(C)

        labels = {k: ",".join(map(str, v)) for k, v in component_nodes.items()}
        nx.draw(C, pos, ax=ax, labels=labels, with_labels=True, node_size=1500,
               node_color='lightgreen', arrows=True, arrowsize=20)
        ax.set_title("Рисунок 3: Конденсация орграфа", fontsize=14, pad=20)
        fig.text(0.5, 0.05, "Узлы представляют компоненты сильной связности, содержащие указанные вершины",
                ha='center', fontsize=12)

        plt.tight_layout(rect=[0, 0.1, 1, 0.95])
        plt.show()

    def visualize_hierarchical_spanning_tree(self):
        """Визуализирует остовное дерево в иерархическом виде с вершиной 1 наверху"""
        import numpy as np
        from collections import deque, defaultdict

        # 1. Построение дерева через BFS с корнем в вершине 1
        T = nx.DiGraph()
        visited = set()
        parent = {}  # Для отслеживания родительских вершин

        # Начинаем с вершины 1
        queue = deque([1])
        visited.add(1)
        parent[1] = None  # У вершины 1 нет родителя

        while queue:
            u = queue.popleft()
            for v in sorted(self.adjacency_list[u]):
                if v not in visited:
                    T.add_edge(u, v)
                    visited.add(v)
                    parent[v] = u
                    queue.append(v)

        # 2. Добавление несвязных компонент (если есть)
        for u in range(1, self.n + 1):
            if u not in visited:
                queue = deque([u])
                visited.add(u)
                parent[u] = None
                while queue:
                    u = queue.popleft()
                    for v in sorted(self.adjacency_list[u]):
                        if v not in visited:
                            T.add_edge(u, v)
                            visited.add(v)
                            parent[v] = u
                            queue.append(v)

        # 3. Определение уровней вершин
        levels = defaultdict(list)
        node_level = {}

        # Находим корни (вершины без родителей)
        roots = [node for node in T.nodes() if parent.get(node) is None]

        for root in roots:
            queue = deque([(root, 0)])
            while queue:
                node, level = queue.popleft()
                levels[level].append(node)
                node_level[node] = level
                for child in T.successors(node):
                    queue.append((child, level + 1))

        if not levels:
            print("Граф не содержит вершин")
            return

        # 4. Создание позиций для всех вершин
        pos = {}
        max_level = max(levels.keys())

        for level, nodes in levels.items():
            num_nodes = len(nodes)
            if num_nodes == 1:
                x_pos = [0.5]
            else:
                x_pos = np.linspace(0, 1, num_nodes)

            for i, node in enumerate(nodes):
                pos[node] = (x_pos[i], max_level - level)

        # 5. Визуализация
        plt.figure(figsize=(10, 8))

        # Проверяем наличие всех вершин в pos
        missing_nodes = set(T.nodes()) - set(pos.keys())
        if missing_nodes:
            print(f"Предупреждение: отсутствуют позиции для вершин {missing_nodes}")
            for node in missing_nodes:
                pos[node] = (0.5, 0)  # Запасная позиция

        # Рисуем ребра
        nx.draw_networkx_edges(T, pos, arrows=True, edge_color='red', width=2)

        # Рисуем вершины
        nx.draw_networkx_nodes(T, pos, node_color='lightblue', node_size=800)
        nx.draw_networkx_labels(T, pos, font_size=12)

        # Добавляем линии уровней
        for level in levels:
            y = max_level - level
            plt.axhline(y=y, color='gray', linestyle='--', alpha=0.3)
            plt.text(1.05, y, f'Уровень {level}', va='center')

        plt.title("Остовное дерево (иерархическое представление)", fontsize=14)
        plt.xlim(-0.1, 1.1)
        plt.axis('off')
        plt.tight_layout()
        plt.show()

def main():
    filename = "Lab05-gr5-20.dat"
    analyzer = DigraphAnalyzer(filename)
    
    print(f"Кол-во вершин: {analyzer.n}")
    print(f"Кол-во ребер: {len(analyzer.edges)}")
    
    print("\nСписки смежности исходного графа:")
    for i in range(1, analyzer.n+1):
        print(f"{i} : {' '.join(map(str, analyzer.adjacency_list[i]))}")
    
    analyzer.print_degrees()
    
    print("\nСписки смежности реверсированного графа:")
    for i in range(1, analyzer.n+1):
        print(f"{i} : {' '.join(map(str, analyzer.reversed_adjacency_list[i]))}")
    
    reachability = analyzer.floyd_warshall()
    print("\nМатрица достижимостей:")
    for i in range(1, analyzer.n+1):
        print(' '.join(map(str, reachability[i][1:])))
    
    strong = analyzer.strong_connectivity_matrix(reachability)
    print("\nМатрица сильной связности:")
    for i in range(1, analyzer.n+1):
        print(' '.join(map(str, strong[i][1:])))
    
    components = analyzer.kosaraju()
    print("\nПринадлежность вершин сильным компонентам:")
    print(' '.join(map(str, components[1:])))
    
    tree_edges = analyzer.spanning_tree()
    print("\nДуги орграфа, входящие в остовное дерево (лес):")
    print(', '.join(f"({u},{v})" for u, v in tree_edges))
    
    # Визуализация
    analyzer.visualize_original_graph()
    analyzer.visualize_components(components)
    analyzer.visualize_condensation(components)
    analyzer.visualize_hierarchical_spanning_tree()

if __name__ == "__main__":
    main()